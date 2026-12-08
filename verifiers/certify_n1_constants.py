"""Arb checks for the retained explicit N=1 Lemma 2(b),(c),(e) constants.

Theorem 3's former NS-specific weight and far-band checks were superseded
by the analytic all-product weight-one vacuum transfer (Lemma W1.4).
Those obsolete checks, including the numerical grid, are not needed here.
"""
import flint
from flint import arb

flint.ctx.dps = 60


def cert_le(lhs: arb, rhs: arb, label: str) -> None:
    if not (lhs.upper() <= rhs.lower()):
        raise AssertionError(f"FAIL [{label}]: {lhs} not <= {rhs}")
    print(f"  PASS [{label}]: {lhs} <= {rhs}")


def cert_ge(lhs: arb, rhs: arb, label: str) -> None:
    if not (lhs.lower() >= rhs.upper()):
        raise AssertionError(f"FAIL [{label}]: {lhs} not >= {rhs}")
    print(f"  PASS [{label}]: {lhs} >= {rhs}")


pi = arb.pi()
xi = arb(1).asinh() / pi
xi_bar = xi * xi / arb(3)

print("=== 1. N=1 Lemma 2 constants (c_tilde >= 39, a = c_tilde/12 >= 3.25) ===")
# 1a. For t <= 4/c_tilde, 4 pi sqrt(a t) = 4 pi sqrt(c_tilde t / 12) <= 4 pi / sqrt(3)
w_max_win = arb(4) * pi / arb(3).sqrt()
Ka_win_max = w_max_win.bessel_i(arb(0))
cert_le(Ka_win_max, arb("214"), "K_a(4/c_tilde) <= I_0(4 pi / sqrt(3)) < 214")

# 1b. For t >= 4/c_tilde and a >= 3.25: w_{a-1} = 4 pi sqrt((a-1) t) >= 4 pi sqrt((1 - 1/3.25)/3)
w_am1_min = arb(4) * pi * ((arb(1) - arb(1) / arb("3.25")) / arb(3)).sqrt()
cert_ge(w_am1_min, arb(6), "w_{a-1} >= 6 for t >= 4/c_tilde, a >= 3.25")
# Check I_0(z) <= 2 I_2(z) for all z >= 6: since I_2(z)/I_0(z) = 1 - (2/z) I_1(z)/I_0(z) >= 1 - 2/z >= 2/3 > 1/2!
cert_ge(arb(1) - arb(2) / arb(6), arb("0.5"), "I_2(z)/I_0(z) >= 1 - 2/z >= 2/3 >= 0.5 for z >= 6")
# On 4/c_tilde <= t <= xi_bar c_tilde: w_a - w_{a-1} = 4 pi sqrt(t) / (sqrt(a) + sqrt(a-1)) <= 4 pi sqrt(12 xi_bar) / (1 + sqrt(1 - 1/3.25))
dw_max = arb(4) * pi * (arb(12) * xi_bar).sqrt() / (arb(1) + (arb(1) - arb(1) / arb("3.25")).sqrt())
cert_le(dw_max, arb("3.85"), "w_a - w_{a-1} <= 3.85 on [4/c_tilde, xi_bar c_tilde]")
# Then K_a / V <= e^{dw_max} * (2 a / (pi^2 t)) = (2 e^{dw_max} / pi^2) * (a/t):
coef_b = arb(2) * dw_max.exp() / (pi * pi)
cert_le(coef_b, arb("9.6"), "2 e^{dw_max} / pi^2 <= 9.6 <= 10")

# 1c. For t >= xi_bar c_tilde, a >= 3.25:
dw_half_min = pi * (arb(12) * xi_bar).sqrt()
cert_ge(dw_half_min, arb("1.762"), "w_a - w_{a-1/2} >= pi sqrt(12 xi_bar) >= 1.762")
w_ahalf_min = arb(4) * pi * ((arb("3.25") - arb("0.5")) * (arb(39) * xi_bar)).sqrt()
cert_ge(w_ahalf_min, arb(21), "w_{a-1/2} >= 21 on t >= xi_bar c_tilde, c_tilde >= 39")
# Amos lower bound I_1(z)/I_0(z) >= z / (1 + sqrt(z^2 + 1)) is increasing in z; evaluate at z = w_ahalf_min:
i1_i0_min = w_ahalf_min / (arb(1) + (w_ahalf_min * w_ahalf_min + arb(1)).sqrt())
cert_ge(i1_i0_min, arb("0.947"), "I_1/I_0 >= 0.947 at z >= w_{a-1/2,min}")
theta_max = (-dw_half_min * i1_i0_min).exp()
cert_ge(arb(1) - arb(2) * theta_max, arb("0.62"), "V/K_a >= 1 - 2 theta >= 0.62 on band")
cert_le((-arb("1.762") * arb("0.947")).exp(), arb("0.189"), "theta <= exp(-1.762 * 0.947) <= 0.189")
cert_ge(arb(1) - arb(2) * arb("0.189"), arb("0.62"), "1 - 2 * 0.189 >= 0.62")

# 1d. Lemma 2(e) threshold window constant 347:
# Recall |g(t)| <= (32/pi) M[g], int_0^\infty |g| <= (16/pi^2) M[g]:
# Check V(1/(4 pi)) >= 2 pi^4 * (1/(4 pi))^2 = pi^2 / 8, so 2 / V(1/(4 pi)) = 16 / pi^2!
# Then int_0^{4/c_tilde} |g| K_a dt <= K_a(4/c_tilde) * int_0^\infty |g| dt <= I_0(4 pi / sqrt(3)) * (16 / pi^2) M[g]!
win_const = Ka_win_max * (arb(16) / (pi * pi))
cert_le(win_const, arb("347"), "I_0(4 pi / sqrt(3)) * (16 / pi^2) <= 347")


print("\nALL RETAINED N=1 LEMMA 2 BALL CHECKS PASSED")
