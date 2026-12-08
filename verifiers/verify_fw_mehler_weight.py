#!/usr/bin/env python3
"""Checks for crossing_sum_rule.tex (Lemmas FW-A and FW-X, Theorem FW-C).

With p = w - 1, u = 4 pi t, sigma = sqrt(u), psi_k := (k!/Gamma(k + w))^{1/2} L_k^{(p)}(u) e^{-u/2} (orthonormal in L^2(u^p du)),
phi = (beta - 1)/(beta + 1), e_beta(t) = e^{-beta u/2}, Xi_beta = e_beta - beta^{-w} e_{1/beta}:
(1) generating function  e_beta = (1 - phi)^w sum_k phi^k L_k^{(p)}(u) e^{-u/2}, and the expansion
    Xi_beta = 2 (2/(beta + 1))^w sum_{k odd} phi^k L_k^{(p)}(u) e^{-u/2} (only odd modes);
(2) orthonormality of psi_k in L^2(u^p du) (quadrature);
(3) Hille-Hardy: sum_k r^k psi_k(u) psi_k(u') = K_r(u, u') := (1 - r)^{-1} (r u u')^{-p/2} e^{-(1+r)(u+u')/(2(1-r))}
    I_p(2 sqrt(r u u')/(1 - r)) (> 0), and its mass m_r(u) = int K_r(u, u') u'^p du' = (2/(1 + r))^w e^{-(1-r)u/(2(1+r))};
(4) Cartesian Mehler exponent: Gaussian domination and completion of the square, by rational arithmetic;
(5) the Laplace identity 2 pi int_0^inf K_alpha(t) e^{-2 pi beta t} dt = beta^{-w} e^{2 pi alpha/beta} that turns the vacuum
    term into the continuum (n1_super_virasoro.tex §4), at sample (w, alpha, beta).
(6) odd total-index expansion for mixed blocks of dimensions 1 and 4 (numerical).
Numerical checks use mpmath at 40 digits. The rational test checks the Gaussian identities in FW-X.
"""
from fractions import Fraction

import mpmath as mp

mp.mp.dps = 40
FAILS = []


def chk(name, ok):
    print(("[PASS] " if ok else "[FAIL] ") + name)
    if not ok:
        FAILS.append(name)


def lags(n, p, u):
    """[L_0^(p)(u), ..., L_{n-1}^(p)(u)] by the three-term recurrence."""
    out = [mp.mpf(1), 1 + p - u]
    for k in range(1, n - 1):
        out.append(((2 * k + 1 + p - u) * out[k] - (k + p) * out[k - 1]) / (k + 1))
    return out[:n]


def lag(k, p, u):
    return lags(k + 1, p, u)[k]


NT = 260


def psi(k, p, u):
    return mp.sqrt(mp.factorial(k) / mp.gamma(k + p + 1)) * lag(k, p, u) * mp.e ** (-u / 2)


def part1():
    worst = 0
    worst_odd = 0
    for w in (1, 2, 3, 5):
        p = w - 1
        for beta in (mp.mpf("0.7"), mp.mpf("1.3"), mp.mpf("2.1")):
            phi = (beta - 1) / (beta + 1)
            for u in (mp.mpf("0.3"), mp.mpf(2), mp.mpf(7)):
                L = lags(NT, p, u)
                ser = mp.fsum(phi ** k * L[k] for k in range(NT)) * mp.e ** (-u / 2)
                worst = max(worst, abs((1 - phi) ** w * ser - mp.e ** (-beta * u / 2)))
                odd = mp.fsum(phi ** k * L[k] for k in range(1, NT, 2)) * mp.e ** (-u / 2)
                xi = mp.e ** (-beta * u / 2) - beta ** (-w) * mp.e ** (-u / (2 * beta))
                worst_odd = max(worst_odd, abs(2 * (2 / (beta + 1)) ** w * odd - xi))
    chk("(1) e_beta = (1-phi)^w sum phi^k L_k^(p) e^{-u/2}: max err %s" % mp.nstr(worst, 3), worst < mp.mpf(10) ** -25)
    chk("(1) Xi_beta = 2(2/(beta+1))^w sum_odd phi^k L_k^(p) e^{-u/2}: max err %s" % mp.nstr(worst_odd, 3), worst_odd < mp.mpf(10) ** -25)


def part2():
    worst = 0
    for w in (1, 3):
        p = w - 1
        for j in range(4):
            for k in range(4):
                v = mp.quad(lambda u: psi(j, p, u) * psi(k, p, u) * u ** p, [0, 20, mp.inf])
                worst = max(worst, abs(v - (1 if j == k else 0)))
    chk("(2) orthonormality in L^2(u^p du), j, k < 4, w in {1, 3}: max err %s" % mp.nstr(worst, 3), worst < mp.mpf(10) ** -20)


def Kr(r, p, u, v):
    return (1 / (1 - r)) * (r * u * v) ** (-mp.mpf(p) / 2) * mp.e ** (-(1 + r) * (u + v) / (2 * (1 - r))) * mp.besseli(p, 2 * mp.sqrt(r * u * v) / (1 - r))


def part3():
    worst = 0
    worst_m = 0
    for w in (1, 2, 4):
        p = w - 1
        for r in (mp.mpf("0.3"), mp.mpf("0.6")):
            for (u, v) in ((mp.mpf("0.5"), mp.mpf("1.7")), (mp.mpf(3), mp.mpf("2.2"))):
                Lu, Lv = lags(NT, p, u), lags(NT, p, v)
                ser = mp.fsum(r ** k * mp.factorial(k) / mp.gamma(k + p + 1) * Lu[k] * Lv[k] for k in range(NT)) * mp.e ** (-(u + v) / 2)
                worst = max(worst, abs(ser - Kr(r, p, u, v)) / Kr(r, p, u, v))
            for u in (mp.mpf("0.5"), mp.mpf(4)):
                m = mp.quad(lambda v: Kr(r, p, u, v) * v ** p, [0, u, 4 * u + 10, mp.inf])
                worst_m = max(worst_m, abs(m - (2 / (1 + r)) ** w * mp.e ** (-(1 - r) * u / (2 * (1 + r)))))
    chk("(3) Hille-Hardy kernel = Abel-summed Laguerre series (relative err %s)" % mp.nstr(worst, 3), worst < mp.mpf(10) ** -20)
    chk("(3) mass m_r(u) = (2/(1+r))^w e^{-(1-r)u/(2(1+r))} (err %s)" % mp.nstr(worst_m, 3), worst_m < mp.mpf(10) ** -15)


def part4():
    exact = True
    for hermite_ratio in (Fraction(1, 2), Fraction(3, 4), Fraction(15, 16)):
        r = hermite_ratio**2
        contraction = 2 * hermite_ratio / (1 + r)
        for y, z in ((0, 0), (1, -2), (3, 4)):
            numerator = (1 + r) * (y**2 + z**2) - 4 * hermite_ratio * y * z
            diagonal = (1 - hermite_ratio)**2 * (y**2 + z**2)
            centred = (1 + r) * (z - contraction * y)**2
            exact &= numerator == diagonal + 2 * hermite_ratio * (y - z)**2
            exact &= numerator == centred + (1 - r)**2 * y**2 / (1 + r)
    chk("(4) Cartesian Mehler diagonal and completed-square identities", exact)


def part5():
    worst = 0
    for w in (1, 2, 4):
        p = w - 1
        for al in (mp.mpf("0.4"), mp.mpf(2)):
            for be in (mp.mpf("0.8"), mp.mpf("1.5")):
                K = lambda t: (t / al) ** (mp.mpf(p) / 2) * mp.besseli(p, 4 * mp.pi * mp.sqrt(al * t))
                v = 2 * mp.pi * mp.quad(lambda t: K(t) * mp.e ** (-2 * mp.pi * be * t), [0, 1, 10, mp.inf])
                worst = max(worst, abs(v / (be ** (-w) * mp.e ** (2 * mp.pi * al / be)) - 1))
    chk("(5) Laplace identity 2 pi int K_alpha e^{-2 pi beta t} = beta^{-w} e^{2 pi alpha/beta} (rel err %s)" % mp.nstr(worst, 3), worst < mp.mpf(10) ** -20)


def part6():
    weights = (mp.mpf("0.5"), mp.mpf(2))
    temperatures = (mp.mpf("0.7"), mp.mpf("1.9"))
    radii_sq = (mp.mpf("0.3"), mp.mpf("2.4"))
    cayley = tuple((beta - 1) / (beta + 1) for beta in temperatures)
    terms = []
    for w, z, u in zip(weights, cayley, radii_sq):
        coeffs = lags(80, w - 1, u)
        terms.append([
            mp.fsum(z**k * coeffs[k] for k in range(parity, len(coeffs), 2))
            for parity in (0, 1)
        ])
    even_left, odd_left = terms[0]
    even_right, odd_right = terms[1]
    prefactor = mp.fprod((1 - z)**w * mp.exp(-u / 2)
                         for z, w, u in zip(cayley, weights, radii_sq))
    odd_sum = 2 * prefactor * (even_left * odd_right + odd_left * even_right)
    thermal = mp.exp(-sum(beta * u for beta, u in zip(temperatures, radii_sq)) / 2)
    reflected = mp.fprod(beta**(-w) * mp.exp(-u / (2 * beta))
                         for beta, w, u in zip(temperatures, weights, radii_sq))
    chk("(6) two-block thermal difference has the odd total-index expansion",
        abs(odd_sum - (thermal - reflected)) < mp.mpf("1e-30"))


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
    part5()
    part6()
    print("ALL PASS" if not FAILS else "FAILURES: " + ", ".join(FAILS))
