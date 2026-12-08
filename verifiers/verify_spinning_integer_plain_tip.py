#!/usr/bin/env python3
"""Check fixed scalar inequalities in the elementary proofs of K.4a(2).

The proof integrates analytic bounds over the whole spin ranges. This script
checks their constants by rational Taylor bounds and evaluates the primitive
at the intersections of the supporting lines used at Delta = 0.072.
"""
from fractions import Fraction as Q

from verify_spinning_integer_k4_exact_checks import (
    PI_HI, PI_LO, _certify_pi, asinh_iv, check, coth_iv, log_iv, sinh_cosh_iv, sqrt_iv,
)


def check_large_spin(z_lo, z_hi):
    d_lo = Q("0.072") * PI_LO**2
    d_hi = Q("0.072") * PI_HI**2
    y_lo = sqrt_iv(z_lo**2 - d_hi / 2)[0]
    y_hi = sqrt_iv(z_hi**2 - d_lo / 2)[1]
    sinh_lo = sinh_cosh_iv(y_lo)[0]
    sinh_hi = sinh_cosh_iv(y_hi)[1]
    check(Q("0.6492") < y_lo and y_hi < Q("0.65"), "endpoint y")
    check(Q("-0.3627") < log_iv(sinh_lo)[0] and log_iv(sinh_hi)[1] < Q("-0.3626"),
          "endpoint log sinh y")
    check(d_hi < Q("0.711"), "endpoint d")
    corner = (8 / PI_HI) * log_iv(sinh_cosh_iv(Q("0.08") * PI_HI)[1])[1]
    corner += 8 * sqrt_iv(2 * (z_hi / PI_LO)**2)[1]
    check(corner < Q("-0.30"), "small-tip bound F23")

    cap = Q("0.385")
    check(2 / (3 * sqrt_iv(Q(3))[0]) < cap, "universal head bound")
    rows = [
        ("0.25", "0.5", "1.8", "1.05", "1.43", "0.463", "0.72", "0.63", "0.057", "0.367"),
        ("0.5", "0.6", "1.25", "0.83", "1.06", "0.65", "0.87", "0.43", "0.18", "0.436"),
        ("0.6", "0.65", "1.25", "0.708", "0.84", "0.744", "1", "0.32", "0.18", "0.449"),
    ]
    for row in rows:
        y0, y1, s0, dm, dp, k, u, c, a, j = map(Q, row)
        check(dm < 2 * (z_lo**2 - y1**2) - PI_HI**2 / 20000
              and 2 * (z_hi**2 - y0**2) < dp, "d limits")
        check(2 * y1 / coth_iv(y1)[0] < k, "k upper bound")
        check(asinh_iv(sinh_cosh_iv(y0)[0] * sinh_cosh_iv(s0)[2])[0] > u, "u cutoff")
        check(coth_iv(u)[1] - 1 < c and coth_iv(s0)[1] - 1 < a, "coth tails")
        root_lo = sqrt_iv(u**2 + dm)[0]
        j_bound = cap / dm if u**2 < dm / 2 else u / root_lo**3
        check(j_bound < j, "tail J")
        root_hi = sqrt_iv(u**2 + dp)[1]
        bound = s0 * cap * (1 + k / dm) + 1 - u / root_hi + k / root_lo + k * c * j / 2
        bound += a * (cap / u + k * (1 + c) * j) / 2
        check(bound < Q("1.95"), "large-spin derivative")
    check(Q("0.1") * PI_LO / Q("0.65")**2 > Q("0.5"), "conversion to df/dDelta")

    lines = [(Q(0), Q("0.6492"))]
    for s, slope, intercept in [
        ("0.6", "0.3417", "0.5469"), ("1.2", "0.6529", "0.2701"), ("2.2", "0.9307", "-0.1743")
    ]:
        s, slope, intercept = map(Q, (s, slope, intercept))
        _, _, cosh_lo, cosh_hi = sinh_cosh_iv(s)
        u0 = asinh_iv(sinh_lo * cosh_lo)[0]
        u1 = asinh_iv(sinh_hi * cosh_hi)[1]
        derivative_lo = 1 / (coth_iv(u0)[1] * coth_iv(s)[1])
        derivative_hi = 1 / (coth_iv(u1)[0] * coth_iv(s)[0])
        check(slope <= derivative_lo and intercept <= u0 - s * derivative_hi, "supporting line")
        lines.append((slope, intercept))
    lines.append((Q(1), Q("-0.3627")))
    crossings = [Q(0)] + [(b1 - b2) / (m2 - m1) for (m1, b1), (m2, b2) in zip(lines, lines[1:])]
    check(crossings == sorted(crossings), "ordered supporting-line crossings")

    def tail_primitive(x, upper):
        return sqrt_iv(x*x + Q("0.711"))[upper] - x

    b = lines[0][1]
    integral = crossings[1] * (1 - b / (b + tail_primitive(b, 1)))
    for i, (m, b) in enumerate(lines[1:-1], 1):
        integral += (tail_primitive(m*crossings[i] + b, 1)
                     - tail_primitive(m*crossings[i+1] + b, 0)) / m
    integral += tail_primitive(crossings[-1] + lines[-1][1], 1)
    check(integral < Q("0.7232") and -Q("0.002") * 8 / PI_HI < Q("-0.005"), "endpoint F")
    print("PASS K.4a(2): scalar bounds for derivative, small tip and supporting lines")


if __name__ == "__main__":
    _certify_pi()
    check_large_spin(*asinh_iv(Q(1)))
