"""
Rigorous ball-arithmetic certificate (flint.arb / flint.acb, 60-digit precision) for the spinless details of
spectral_rigidity.tex Lemma V and remainder.tex Proposition 1.3. It certifies the numbers only; the Sturm
comparison and the analytic steps are proved in the notes:
  1. spectral_rigidity.tex §2 (Lemma V sign claims):
     - Enclosures of Airy zeros a_1 .. a_12 via flint.arb.airy_ai_zero.
     - Enclosures of d_0 = |a_2 - a_1|/2 and gaps Delta_k = |a_{k+1} - a_k| for 1 <= k <= 11.
     - Certification that Delta_1 < |a_1|, Delta_k > d_0 for 1 <= k <= 9 (min is Delta_9 > 0.89259),
       and Delta_10 < 0.86272 < 0.87492 < d_0. Together with the analytic Sturm comparison proof
       that Delta_{k+1} < Delta_k for all k >= 1, this certifies that (-d_0, d_0) subset (-Delta_{f-1}, Delta_f)
       holds if and only if 1 <= f <= 9.
  2. remainder.tex §1.3 (Proposition 1.3 Hadamard finite-part integral I_M(infty)):
     - Exact hyperbolic representation I_M(infty) = int_{xi_*}^infty (Phi_M(x) - (x - xi_*)^{-3/2}) dx.
     - Rigorous complex-analytic Gauss-Legendre enclosure (flint.acb.integral) on [xi_*, xi_* + 16],
       combined with an explicit rigorous analytic tail bound on [xi_* + 16, infty).
"""
import flint
from flint import arb, acb

flint.ctx.dps = 60


def cert_lt(lhs: arb, rhs: arb, label: str) -> None:
    """Rigorously certify lhs < rhs using outward-rounded ball endpoints (no float comparisons)."""
    if not (lhs.upper() < rhs.lower()):
        raise AssertionError(f"FAIL [{label}]: {lhs} not strictly < {rhs}")
    print(f"  PASS [{label}]: {lhs} < {rhs}")


def cert_in(val: arb, lo_str: str, hi_str: str, label: str) -> None:
    """Rigorously certify val subset [lo_str, hi_str]."""
    lo = arb(lo_str)
    hi = arb(hi_str)
    if not (lo.upper() <= val.lower() and val.upper() <= hi.lower()):
        raise AssertionError(f"FAIL [{label}]: {val} not enclosed in [{lo_str}, {hi_str}]")
    print(f"  PASS [{label}]: {val} in [{lo_str}, {hi_str}]")


print("=== 1. Airy-zero gap enclosures for a research note §2 (Lemma V) ===")
a = [None] + [arb.airy_ai_zero(k) for k in range(1, 13)]
Delta = [None] + [a[k] - a[k + 1] for k in range(1, 12)]  # a_k > a_{k+1}, so Delta_k = |a_{k+1} - a_k| > 0
d0 = Delta[1] / arb(2)

print(f"  a_1      = {a[1]}")
print(f"  a_2      = {a[2]}")
print(f"  a_9      = {a[9]}")
print(f"  a_10     = {a[10]}")
print(f"  a_11     = {a[11]}")
print(f"  Delta_1  = {Delta[1]}")
print(f"  d_0      = {d0}")
print(f"  Delta_9  = {Delta[9]}")
print(f"  Delta_10 = {Delta[10]}")

cert_in(d0, "0.8749210", "0.8749211", "d_0 = |a_2 - a_1|/2")
cert_in(Delta[1], "1.7498420", "1.7498422", "Delta_1 = |a_2 - a_1|")
cert_in(Delta[9], "0.8927611", "0.8927613", "Delta_9 = |a_10 - a_9|")
cert_in(Delta[10], "0.8627122", "0.8627124", "Delta_10 = |a_11 - a_10|")
cert_lt(Delta[1], -a[1], "Delta_1 < |a_1|")

for k in range(1, 11):
    cert_lt(Delta[k + 1], Delta[k], f"Delta_{k+1} < Delta_{k}")
for k in range(1, 10):
    cert_lt(d0, Delta[k], f"d_0 < Delta_{k} (f={k})")
cert_lt(Delta[10], d0, "Delta_10 < d_0 (counterexample threshold f=10)")


print("\n=== 2. Rigorous ball enclosure of I_M(infty) for a research note Proposition 1.3 ===")
pi_c = acb.pi()
xi_c = acb(1).asinh() / pi_c
den_c = xi_c.sqrt() * (acb(1) - (-acb(4) * pi_c * xi_c).exp()) ** 2 / (acb("0.5") * pi_c * xi_c).cosh() ** 2


def z_over_tanh(z: acb) -> acb:
    # Exact holomorphic continuation z / tanh(z) = cosh(z) / (sinh(z)/z) = cosh(z) / sinc_pi(-i z / pi)
    return z.cosh() / ((-acb(0, 1) * z / pi_c).sinc_pi())


def F_of_r(r: acb) -> acb:
    """Holomorphic function F(r) = r^{3/2} Phi_M(xi_* + r) on {|r| < xi_*} (the factor sqrt(x) has its branch point
    at r = -xi_* = -0.28; the radius 0.1 used below lies inside), satisfying F(0) = 1."""
    x = xi_c + r
    num = x.sqrt() * (acb(1) - (-acb(4) * pi_c * x).exp()) ** 2 / (acb("0.5") * pi_c * x).cosh() ** 2
    fac = z_over_tanh(acb("0.5") * pi_c * r) / (acb(2).sqrt() * (acb("0.5") * pi_c * (x + xi_c)).tanh())
    return (num / den_c) * (fac ** acb("1.5"))


def g_via_cauchy(r: acb) -> acb:
    """Removable-singularity quotient (F(r) - 1)/r on |r| <= 0.04 via Cauchy's formula on |w| = 0.1 < xi_*."""
    R_circ = acb("0.1")
    return (
        acb.integral(
            lambda th, _: (F_of_r(R_circ * (acb(0, 1) * th).exp()) - acb(1))
            / (R_circ * (acb(0, 1) * th).exp() - r),
            acb(0),
            acb(2) * pi_c,
        )
        / (acb(2) * pi_c)
    )


S_cut = acb("4.0")
s_mid = acb("0.05")
# Check |w| = 0.1 < xi_* rigorously
cert_lt(arb("0.1"), xi_c.real, "Cauchy radius 0.1 < xi_* (branch point of sqrt(x) at r = -xi_*)")

I0 = acb.integral(lambda s, _: acb(2) * g_via_cauchy(s * s), acb(0), s_mid).real
I1 = acb.integral(lambda s, _: acb(2) * (F_of_r(s * s) - acb(1)) / (s * s), s_mid, S_cut).real
I_trunc = I0 + I1 - (arb(2) / S_cut.real)

# Rigorous analytic tail bound on int_{X_0}^infty Phi_M(x) dx > 0, where X_0 = xi_* + 16 > 16:
# On x >= X_0: sqrt(x) <= x, (1 - e^{-4 pi x})^2 <= 1, sech^2(pi x / 2) <= 4 e^{-pi x},
# tanh(pi(x - xi_*)/2) >= tanh(8 pi), tanh(pi(x + xi_*)/2) >= tanh(8 pi).
pi_r = arb.pi()
xi_r = xi_c.real
X0 = xi_r + arb(16)
th_min = (arb(8) * pi_r).tanh()
cert_lt(arb(0), th_min, "tanh(8 pi) > 0")
ratio_hi = (pi_r / (arb(2) * arb(2).sqrt() * th_min * th_min)) ** arb("1.5")
tail_hi = (arb(4) * ratio_hi / den_c.real) * ((pi_r * X0 + arb(1)) / (pi_r * pi_r)) * (-pi_r * X0).exp()
cert_lt(arb(0), tail_hi, "tail_hi > 0")
cert_lt(tail_hi, arb("1e-20"), "tail_hi < 1e-20")

# Enclose I_M(infty) in I_trunc + [0, tail_hi]
tail_interval = arb.union(arb(0), tail_hi)
I_M_inf = I_trunc + tail_interval
print(f"  I_M(xi_* + 16) = {I_trunc}")
print(f"  tail_hi        = {tail_hi}")
print(f"  I_M(infty)     = {I_M_inf}")
cert_in(I_M_inf, "-3.489789990486154272", "-3.489789990486154270", "I_M(infty)")
cert_lt(I_M_inf, arb(0), "I_M(infty) < 0")

print("\nALL SPINLESS DETAIL CERTIFICATES PASSED!")
