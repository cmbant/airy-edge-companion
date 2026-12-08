#!/usr/bin/env python3
"""Verification checks for positive_mixtures.tex.

Checks:
  (1) Exact rational arithmetic: seven-hole product in the ramped-comb floor
      and the lower bound c_fl = 0.700 * 0.7056 > 0.493.
  (2) Mixed Cardy weight V_mix: exact Laplace identity, positivity, uniform
      Cardy asymptote V_mix/(2x)^{w-1}as(nL) = A(x) + O(1/n) at w=1 and w=2,
      and rebasing u_n(t) - u_{n'}(t) = O(n^{-1/3}) for r_min > 0.
  (3) Negative regression for five-term collar holomorphy: explicit positive
      mixture whose amplitude A(F(v)) vanishes strictly inside |Im v| < 1/8.
  (4) Hermite-Biehler Wronskian, perturbation sign pattern (m=1..4), and
      tapered harmonic bound S_K(j) for m_0 = 3 and m_0 = 4.
  (5) Mixed boundary outer-function jets (g_1, g_3) via (I_1, I_3): reproduces
      Virasoro and N=1 NS closed forms and matches direct Cauchy/Taylor
      evaluation of L_f(P(z)) on a two-component shifted mixture.
"""

from fractions import Fraction
import mpmath as mp

mp.mp.dps = 30

PI = mp.pi
XI_STAR = mp.asinh(1) / PI
BAR_XI = XI_STAR**2 / 3
KTIP = mp.mpf(8) / 9 * mp.sqrt(2 * mp.sqrt(2) * PI)
BETA = (3 * KTIP / 4) ** (mp.mpf(2) / 3)


def check_1_exact_hole_product():
    prod = Fraction(1, 1)
    for m in range(1, 5):
        # 1 + 1 / (16 * (m - 1/2)^2) = 1 + 1 / (4 * (2m - 1)^2)
        denom = 4 * (2 * m - 1) ** 2
        prod *= Fraction(denom, denom + 1)
    for m in range(1, 4):
        denom = 16 * m * m
        prod *= Fraction(denom, denom + 1)
    expected = Fraction(16647192576, 23591176505)
    assert prod == expected, f"got {prod}, expected {expected}"
    assert prod > Fraction(7056, 10000)
    c_fl = Fraction(7, 10) * Fraction(7056, 10000)
    assert c_fl == Fraction(49392, 100000) > Fraction(493, 1000)
    print(f"[1] PASS exact seven-hole product = {prod} = {float(prod):.10f} > 0.7056; c_fl = {float(c_fl):.5f} > 0.493")


def expand_product(mus):
    """Expand prod(1 - q^mu) as dict {exponent: coeff}."""
    terms = {mp.mpf(0): mp.mpf(1)}
    for mu in mus:
        mu = mp.mpf(mu)
        nxt = {}
        for e, c in terms.items():
            nxt[e] = nxt.get(e, mp.mpf(0)) + c
            nxt[e + mu] = nxt.get(e + mu, mp.mpf(0)) - c
        terms = {e: c for e, c in nxt.items() if c != 0}
    return terms


def K_w(w, alpha, t):
    if alpha == 0:
        return (2 * PI * t) ** (w - 1) / mp.gamma(w)
    z = 4 * PI * mp.sqrt(alpha * t)
    return (t / alpha) ** (mp.mpf(w - 1) / 2) * mp.besseli(w - 1, z)


def V_mix_eval(w, n, comps, t):
    a = mp.mpf(n) / 12
    val = mp.mpf(0)
    for d_i, r_i, mus in comps:
        terms = expand_product(mus)
        for u, c in terms.items():
            val += mp.mpf(d_i) * c * K_w(w, a - mp.mpf(r_i) - u, t)
    return val


def A_mix_eval(comps, x):
    val = mp.mpf(0)
    for d_i, r_i, mus in comps:
        qprod = mp.mpf(1)
        for mu in mus:
            qprod *= 1 - mp.exp(-4 * PI * mp.mpf(mu) * x)
        val += mp.mpf(d_i) * mp.exp(-4 * PI * mp.mpf(r_i) * x) * qprod
    return val


def check_2_mixed_cardy_weight():
    # Mixture of Virasoro (r=0), shifted N=1 NS (r=1/2), and shifted Q=1 (r=1)
    comps = [
        (mp.mpf(1), mp.mpf(0), [1, 1]),
        (mp.mpf(2), mp.mpf("0.5"), [mp.mpf("0.5"), mp.mpf("0.5")]),
        (mp.mpf("0.5"), mp.mpf(1), []),
    ]
    for w in (1, 2):
        # Laplace check at n = 36 (a = 3 >= S_max = 2) and beta = 0.7
        n_lap = 36
        beta = mp.mpf("0.7")
        lhs = 2 * PI * mp.quad(lambda t: V_mix_eval(w, n_lap, comps, t) * mp.exp(-2 * PI * beta * t), [0, mp.inf])
        a = mp.mpf(n_lap) / 12
        rhs = mp.mpf(0)
        for d_i, r_i, mus in comps:
            qprod = mp.mpf(1)
            for mu in mus:
                qprod *= 1 - mp.exp(-2 * PI * mp.mpf(mu) / beta)
            rhs += mp.mpf(d_i) * beta ** (-w) * mp.exp(2 * PI * (a - mp.mpf(r_i)) / beta) * qprod
        rel_lap = abs(lhs - rhs) / abs(rhs)
        assert rel_lap < mp.mpf("1e-18"), f"Laplace mismatch w={w}: {rel_lap}"

        # Asymptotic bracket err * n bounded uniformly across x in [xi*/2, 2.0]
        max_scaled = mp.mpf(0)
        for n in (200, 800):
            for x_val in (XI_STAR / 2, XI_STAR, mp.mpf("0.8"), mp.mpf("2.0")):
                t = mp.mpf(n) * x_val**2 / 3
                Vval = V_mix_eval(w, n, comps, t)
                assert Vval > 0
                assert Vval <= mp.mpf("3.5") * K_w(w, mp.mpf(n) / 12, t)
                L = 2 * PI * x_val / 3
                as_val = mp.exp(n * L) / mp.sqrt(2 * PI * n * L)
                ratio = Vval / ((2 * x_val) ** (w - 1) * as_val)
                err = abs(ratio - A_mix_eval(comps, x_val))
                max_scaled = max(max_scaled, n * err)
        assert max_scaled < 50, f"Asymptote error too large w={w}: {max_scaled}"
        print(f"[2] PASS w={w}: Laplace rel err = {float(rel_lap):.2e}; max n*|V/(2x)^(w-1)as - A(x)| = {float(max_scaled):.4f}")

    # Rebasing check for r_min = 1/3 > 0
    r_min = mp.mpf(1) / 3
    for n in (1000, 8000):
        n_p = n - 12 * r_min
        t = BAR_XI * n_p + mp.mpf("0.5") * n_p ** (mp.mpf(1) / 3)
        b_n = mp.sqrt(3 * t / n)
        b_p = mp.sqrt(3 * t / n_p)
        u_n = -BETA * n ** (mp.mpf(2) / 3) * (b_n - XI_STAR)
        u_p = -BETA * n_p ** (mp.mpf(2) / 3) * (b_p - XI_STAR)
        J_ratio = (b_n * n ** (mp.mpf(1) / 3)) / (b_p * n_p ** (mp.mpf(1) / 3))
        diff_scaled = n ** (mp.mpf(1) / 3) * (u_n - u_p)
        pred = 6 * BETA * r_min * XI_STAR
        assert abs(diff_scaled - pred) < mp.mpf("0.05")
        assert abs(J_ratio - 1) < mp.mpf("0.01")
    print(f"[2b] PASS rebasing r_min=1/3: n^(1/3)(u_n - u_n') -> {float(6*BETA*r_min*XI_STAR):.6f}, J_n/J_n' -> 1")


def check_3_collar_zero_obstruction():
    # Positive mixture A(b) = 1 + d * exp(-12*pi*b) (r_1=0, Q_1=1; r_2=3, Q_2=1).
    # On the strip collar |Im v| <= 1/8 of ctu.5, F(v) = (1/pi) arcsinh(cosh(pi*v)).
    # Fix Re v = 1, solve Im(12*F(1 + i*y)) = 1 for y in (0, 1/8).
    def F_map(v):
        return mp.asinh(mp.cosh(PI * v)) / PI

    y_star = mp.findroot(lambda y: mp.im(12 * F_map(1 + 1j * y)) - 1, mp.mpf("0.084"))
    assert 0 < y_star < mp.mpf("0.125"), f"y_star={y_star} not in (0, 1/8)"
    b_star = F_map(1 + 1j * y_star)
    d_star = mp.exp(12 * PI * mp.re(b_star))
    assert d_star > 0
    A_val = 1 + d_star * mp.exp(-12 * PI * b_star)
    assert abs(A_val) < mp.mpf("1e-25"), f"A_val = {A_val}"
    print(f"[3] PASS collar-zero negative regression: 1 + d*exp(-12*pi*F(v)) vanishes at v = 1 + {float(y_star):.6f}i (|Im v| < 1/8), d = {float(d_star):.4e}, |A| = {float(abs(A_val)):.2e}")


def check_4_hb_identities_and_taper():
    # Test m_0 = 3: H(u) = -1 + i*u (root -i in C_-), P(u)=u, Q(u)=-1, N=u*Ai - Ai'
    # Test m_0 = 4: H(u) = (1+i)(u+i) = (u-1) + i*(u+1), P=u+1, Q=u-1
    cases = [
        (3, lambda u: u, lambda u: mp.mpf(-1), lambda u: mp.mpf(1), lambda u: mp.mpf(0)),
        (4, lambda u: u + 1, lambda u: u - 1, lambda u: mp.mpf(1), lambda u: mp.mpf(1)),
    ]
    for m0, P, Q, Pp, Qp in cases:
        N = lambda u: P(u) * mp.airyai(u) + Q(u) * mp.airyai(u, derivative=1)
        Np = lambda u: (Pp(u) + u * Q(u)) * mp.airyai(u) + (P(u) + Qp(u)) * mp.airyai(u, derivative=1)
        D = lambda u: P(u) * (P(u) + Qp(u)) - Q(u) * (Pp(u) + u * Q(u))

        # Find a negative zero of N near a_5
        a5 = mp.airyaizero(5)
        t_zero = mp.findroot(N, a5 + mp.mpf("0.2"))
        assert abs(N(t_zero)) < mp.mpf("1e-24")
        wronsk_err = abs(Np(t_zero) + D(t_zero) * mp.airyai(t_zero) / Q(t_zero))
        assert wronsk_err < mp.mpf("1e-22"), f"Wronskian error m0={m0}: {wronsk_err}"
        assert D(t_zero) > 0

    # Sign pattern check for m = 1, 2, 3, 4: p_j = z_j + (-1)^{m+j} eps (j < m), p_m = z_m - delta/2
    for m in range(1, 5):
        zs = [mp.mpf(1 - 2 * j) for j in range(1, m + 1)]  # ordered z_1 > ... > z_m, z_m < 0
        eps = mp.mpf("1e-3")
        delta = mp.mpf("0.1")
        ps = [zs[j] + ((-1) ** (m + j + 1)) * eps for j in range(m - 1)] + [zs[m - 1] - delta / 2]
        assert all(ps[i] > ps[i + 1] for i in range(m - 1))
        for j in range(m):
            val = ((-1) ** m) * mp.fprod([zs[j] - ps[i] for i in range(m)])
            if j < m - 1:
                assert val > 0, f"m={m}, j={j+1}: expected >0, got {val}"
            else:
                assert val < 0, f"m={m}, j=m: expected <0, got {val}"

    # Tapered harmonic bound S_K(j) <= C for K = 400
    K = 400
    r = K // 2
    L = K - r
    q = r // 2
    theta = lambda k: 1.0 if k <= r else (K - k) / L
    max_S = -1e9
    for j in range(r - 6, K):
        s_val = sum(theta(k) / (j - k) for k in range(q + 1, j)) - sum(theta(k) / (k - j) for k in range(j + 1, K + 1))
        max_S = max(max_S, s_val)
    assert max_S < 2.0, f"S_K(j) unexpectedly large: {max_S}"
    print(f"[4] PASS HB Wronskian (m0=3,4, err<1e-22), perturbation signs (m=1..4), max S_400(j) = {max_S:.4f}")


def outer_jets_from_A(w, A_func, Ap_func):
    """Compute (g_1, g_3) from I_1, I_3 of the mixed boundary problem."""
    A0 = A_func(XI_STAR)

    def x_of_t(t):
        q = mp.sqrt(1 + t * t)
        return mp.asinh(mp.sqrt(q)) / PI

    def f_of_t(t):
        return mp.log(A_func(x_of_t(t)) / A0)

    def ell_of_t(t):
        # f'(t)/t = (A'(x)/A(x)) * (1 / (2*pi*q^(3/2)*sqrt(1+q)))
        q = mp.sqrt(1 + t * t)
        x = mp.asinh(mp.sqrt(q)) / PI
        return (Ap_func(x) / A_func(x)) / (2 * PI * q ** (mp.mpf(3) / 2) * mp.sqrt(1 + q))

    ell0 = ell_of_t(mp.mpf(0))
    I1 = mp.quad(ell_of_t, [0, 1, 10, 100, mp.inf])
    I3 = (
        mp.quad(lambda t: (ell_of_t(t) - ell0) / (t * t), [0, mp.mpf("0.1")], method="gauss-legendre")
        + mp.quad(lambda t: (ell_of_t(t) - ell0) / (t * t), [mp.mpf("0.1"), 1, 10, 100, mp.inf])
    )
    g1 = 2 * w - 3 - 2 / PI + 8 * I1 / PI
    g3 = mp.mpf(7) / 3 * (2 * w - 3) - mp.mpf(10) / (9 * PI) - 24 * I1 / PI - 128 * I3 / (3 * PI)
    return g1, g3, I1, I3, ell0, f_of_t


def check_5_outer_jets():
    # (a) Reproduce Virasoro (w=1, Q=(1-q)^2) and N=1 NS (w=1, Q=(1-q^{1/2})^2)
    g1_vir, g3_vir, _, _, _, _ = outer_jets_from_A(
        1,
        lambda x: (1 - mp.exp(-4 * PI * x)) ** 2,
        lambda x: 8 * PI * mp.exp(-4 * PI * x) * (1 - mp.exp(-4 * PI * x)),
    )
    g1_vir_ex = 3 + 6 / PI - 16 * mp.sqrt(2) * XI_STAR
    g3_vir_ex = 7 - 18 / PI - 16 * mp.sqrt(2) / 3 * XI_STAR
    assert abs(g1_vir - g1_vir_ex) < mp.mpf("1e-22")
    assert abs(g3_vir - g3_vir_ex) < mp.mpf("1e-20")

    g1_n1, g3_n1, _, _, _, _ = outer_jets_from_A(
        1,
        lambda x: (1 - mp.exp(-2 * PI * x)) ** 2,
        lambda x: 4 * PI * mp.exp(-2 * PI * x) * (1 - mp.exp(-2 * PI * x)),
    )
    g1_n1_ex = 3 - 2 / PI - 8 * mp.sqrt(2) * XI_STAR
    g3_n1_ex = 7 - mp.mpf(106) / (9 * PI) - 8 * mp.sqrt(2) / 3 * XI_STAR
    assert abs(g1_n1 - g1_n1_ex) < mp.mpf("1e-22")
    assert abs(g3_n1 - g3_n1_ex) < mp.mpf("1e-20")

    # (b) Genuine two-component mixture: A(x) = (1 - e^{-4pi x})^2 + e^{-2pi x} (1 - e^{-2pi x})^2
    A_mix = lambda x: (1 - mp.exp(-4 * PI * x)) ** 2 + mp.exp(-2 * PI * x) * (1 - mp.exp(-2 * PI * x)) ** 2
    Ap_mix = lambda x: (
        8 * PI * mp.exp(-4 * PI * x) * (1 - mp.exp(-4 * PI * x))
        - 2 * PI * mp.exp(-2 * PI * x) * (1 - mp.exp(-2 * PI * x)) ** 2
        + 4 * PI * mp.exp(-4 * PI * x) * (1 - mp.exp(-2 * PI * x))
    )
    g1_m, g3_m, I1, I3, ell0, f_of_t = outer_jets_from_A(1, A_mix, Ap_mix)

    # Independent check: evaluate L_f(P) = (2P/pi) int_0^inf f(t)/(t^2 + P^2) dt at small P
    # and match Taylor series 2*I1/pi * P - (ell0/2) * P^2 - 2*I3/(3*pi) * P^3
    def Lf(P):
        return (2 * P / PI) * mp.quad(lambda t: f_of_t(t) / (t * t + P * P), [0, P, 1, 10, 100, mp.inf])

    # Richardson check of (L_f(P) - (2I1/pi)*P + (ell0/2)*P^2) / P^3 -> -2*I3/(3*pi)
    P_test = mp.mpf("1e-3")
    rem_cub = (Lf(P_test) - (2 * I1 / PI) * P_test + (ell0 / 2) * P_test**2) / (P_test**3)
    target_cub = -2 * I3 / (3 * PI)
    assert abs(rem_cub - target_cub) < mp.mpf("1e-3"), f"L_f cubic check failed: {rem_cub} vs {target_cub}"
    # Also check linear term at P = 1e-4
    P_lin = mp.mpf("1e-4")
    rem_lin = (Lf(P_lin) / P_lin) - (2 * I1 / PI)
    assert abs(rem_lin + (ell0 / 2) * P_lin) < mp.mpf("1e-7")
    print(f"[5] PASS outer jets: Vir err < 1e-16, N=1 err < 1e-16; sample mixture (w=1): g1={float(g1_m):.10f}, g3={float(g3_m):.10f}, L_f cubic rel err = {float(abs(rem_cub - target_cub)/abs(target_cub)):.2e}")


if __name__ == "__main__":
    check_1_exact_hole_product()
    check_2_mixed_cardy_weight()
    check_3_collar_zero_obstruction()
    check_4_hb_identities_and_taper()
    check_5_outer_jets()
    print("ALL CHECKS PASSED")
