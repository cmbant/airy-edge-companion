#!/usr/bin/env python3
# log: verify_ce_laplace_endpoints.txt
"""Check the endpoint constants in eq:ce-laplace-endpoints.

The symbolic checks concern the leading tail models. The one-level numerical
check integrates the exact Laplace ODE with the known Airy-square forcing.
The uniform remainder estimates are proved in the paper.
"""

import mpmath as mp
import sympy as sp


def check_model_constants():
    x, y, t = sp.symbols("x y t", positive=True)
    s = sp.symbols("s", real=True)
    # Integration by parts in the averaged negative-axis tail.
    moment = 2 * y * sp.integrate(x ** (-sp.S.Half) * sp.exp(-y * x), (x, 0, sp.oo))
    assert sp.simplify(moment / (2 * sp.pi) - sp.sqrt(y / sp.pi)) == 0
    print("PASS [exact] averaged left-tail coefficient = 1/sqrt(pi)")

    # u = t^2 and t = y/2 + s/sqrt(y) at the positive-axis saddle.
    phase = y * t**2 - sp.Rational(4, 3) * t**3 - y**3 / 12
    saddle = y / 2 + s / sp.sqrt(y)
    gauss_phase = sp.limit(sp.expand(phase.subs(t, saddle)), y, sp.oo)
    density = sp.limit(2 * y**2 / saddle**2, y, sp.oo)
    gaussian_mass = sp.integrate(density * sp.exp(gauss_phase), (s, -sp.oo, sp.oo))
    assert sp.simplify(gauss_phase + s**2) == 0
    assert sp.simplify(gaussian_mass / (4 * sp.pi) - 2 / sp.sqrt(sp.pi)) == 0
    print("PASS [exact] positive-axis saddle coefficient in modulus = 2/sqrt(pi)")


def check_airy_example():
    with mp.workdps(40):
        a1 = mp.airyaizero(1)

        def normalized_transform(y):
            # (d/dy - a1) F_Ai = exp(y^3/12)/(2 sqrt(pi*y)), F_Ai(0) = 0.
            # Substitute the integration variable y*s^2 in the solution.
            return mp.sqrt(y / mp.pi) * mp.quad(
                lambda s: mp.exp(a1 * y * (1 - s**2) + y**3 * (s**6 - 1) / 12),
                [0, 1],
            )

        small_y = mp.mpf("1e-8")
        large_y = mp.mpf(40)
        small_ratio = normalized_transform(small_y) / mp.sqrt(small_y / mp.pi)
        large_ratio = normalized_transform(large_y) * mp.sqrt(mp.pi) * large_y**mp.mpf("2.5") / 2
        assert abs(small_ratio - 1) < mp.mpf("1e-6")
        assert abs(large_ratio - 1) < mp.mpf("0.01")
    print("PASS [numerical] one-level ODE quadrature agrees with both endpoint coefficients")


if __name__ == "__main__":
    check_model_constants()
    check_airy_example()
