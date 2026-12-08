#!/usr/bin/env python3
"""Exact symbolic and 300-bit ball-arithmetic certificates for:

  Part A  Theorems H.7a & H.7b (a research note and a research note):
          exact closed rational-Airy formulas for the Neumann resolvent kernels Sigma_2, Sigma_3,
          unweighted diagonal T_N(u), single-resolvent complement D_t^N(u), boundary linear
          resolvent L_t^N(u), removable limits at u = 0 and u = t, exact u = -x symbol formulas
          (where r_0 cancels from all remainders), and the exact cancellation of the low-mode
          +(B_h / x^2) Ai'(-x)^2 oscillatory term in S_h^perp(-x) = S_h^unproj(-x) - L_h(-x)^2 / B_h.
  Part B  Proposition H.11(1) & Theorem H.13 (a research note / a research note):
          rigorous 300-bit python-flint ball enclosures proving tilde(-2 G_2)(2 i) < -0.061 < 0
          for m = 2, N = Ai', and tilde(-2 G_3)(0.8 i) < -0.085 < 0 for m = 3, N = u Ai - Ai'
          (including complete root isolation of t_1 > t_2 > t_3 on [-4.31, +oo) and the Wronskian
          right-tail bound on [6, +oo)).
  Part C  Proposition E.5 (a research note):
          300-bit ball verification of the elementary inequalities proving A(x) < 4/5 on x >= 2
          and A(x(L)) < 0.012, (1 - phi)^2 + (1 - A) phi > 175/256 on L >= 4 (plus direct adaptive
          covering of x in [2, e^{16}], i.e. L from about 0.73 to about 16),
          and 300-bit enclosure of GT.4a's b_tip(kappa_spline) at (p, lam, gam, R) = (3/4, 1, 1, 5/2).

Claim class: exact-symbolic / ball-arithmetic (interval) certificate (sympy + 300-bit python-flint ball arithmetic),
except for the final 4-line numerical cross-check against a 20000-mode Neumann spectral sum, which is
explicitly tagged [numerical evidence].
"""
import sys
import numpy as np
import sympy as sp
from flint import acb, arb, ctx
from scipy.special import ai_zeros, airy

ctx.prec = 300
ok_all = True


def check(cond, msg):
    global ok_all
    cond = bool(cond)
    ok_all &= cond
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}", flush=True)


# =============================================================================================
print("=== Part A: Symbolic Neumann CR.1 / CR.3 / CR.4 identities (Theorems H.7a & H.7b) ===")
u, t, x, r0, rt = sp.symbols("u t x r0 rt", real=True)
rN = sp.Function("rN")
Ai, Aip = sp.symbols("Ai Aip", real=True)
Bh = sp.Symbol("Bh", positive=True)
qh, qtilde = sp.symbols("qh qtilde", real=True)

Sigma2_u = (rN(u) - r0) / u
Sigma2_t = (rt - r0) / t
Sigma3_u = (1 - Sigma2_u) / u

# Riccati equation rN'(u) = 1 - u * rN(u)^2 for rN(u) = Ai(u)/Ai'(u)
dSigma3 = sp.diff(Sigma3_u, u).subs(sp.Derivative(rN(u), u), 1 - u * rN(u) ** 2)
TN_from_diff = sp.expand((-dSigma3).subs(rN(u), Ai / Aip) * Aip ** 2)
TN_formula = (2 * (u + r0) * Aip ** 2 - 2 * Ai * Aip - u ** 2 * Ai ** 2) / u ** 3
check(sp.simplify(TN_from_diff - TN_formula) == 0,
      "(H.35c) T_N(u) = -Ai'(u)^2 Sigma_3'(u) matches closed rational-Airy formula [sympy]")

F_tu = (Sigma2_u - Sigma2_t) / (t - u)
dF_tu = sp.diff(F_tu, u).subs(sp.Derivative(rN(u), u), 1 - u * rN(u) ** 2)
Dt_from_diff = sp.expand((-dF_tu).subs(rN(u), Ai / Aip) * Aip ** 2)
Dt_formula = (Ai ** 2 / (t - u)
              + (t - 2 * u) / (u ** 2 * (t - u) ** 2) * Ai * Aip
              + (t * u * (u - t) - r0 * (t - u) ** 2 + rt * u ** 2) / (t * u ** 2 * (t - u) ** 2) * Aip ** 2)
check(sp.simplify(Dt_from_diff - Dt_formula) == 0,
      "(H.35c) D_t^N(u) = -Ai'(u)^2 d_u[(Sigma_2(u)-Sigma_2(t))/(t-u)] matches closed form [sympy]")

Lt_from_pf = sp.expand((-F_tu).subs(rN(u), Ai / Aip) * Aip)
Lt_formula = (-t * Ai + (r0 * (t - u) + rt * u) * Aip) / (t * u * (t - u))
check(sp.simplify(Lt_from_pf - Lt_formula) == 0,
      "(H.35c) L_t^N(u) = -Ai'(u) (Sigma_2(u)-Sigma_2(t))/(t-u) matches closed form [sympy]")

# Removable singularities at u = 0 and u = t via Airy ODE Ai''(w) = w Ai(w)
Aip0 = sp.Symbol("Aip0", real=True)
Ai0 = r0 * Aip0
Ai_ser0 = Ai0 + Aip0 * u + Ai0 * u ** 3 / 6 + 2 * Aip0 * u ** 4 / 24 + 2 * Ai0 * u ** 5 / 120
Aip_ser0 = sp.diff(Ai_ser0, u)
TN_lim0 = sp.limit(TN_formula.subs({Ai: Ai_ser0, Aip: Aip_ser0}), u, 0)
Lt_lim0 = sp.limit(Lt_formula.subs({Ai: Ai_ser0, Aip: Aip_ser0}), u, 0)
check(sp.simplify(TN_lim0 - (-sp.Rational(2, 3) * r0 * Aip0 ** 2)) == 0
      and sp.simplify(Lt_lim0 - Aip0 * (rt - r0 - t) / t ** 2) == 0,
      "removable limits at u -> 0: T_N(0) = -(2/3) r_0 Ai'(0)^2 and L_t^N(0) finite [sympy]")

Aipt = sp.Symbol("Aipt", real=True)
Ait = rt * Aipt
h_s = sp.Symbol("h_s", real=True)
Ai_sert = Ait + Aipt * h_s + t * Ait * h_s ** 2 / 2 + (Ait + t * Aipt) * h_s ** 3 / 6
Aip_sert = sp.diff(Ai_sert, h_s)
Dt_limt = sp.limit(Dt_formula.subs({u: t + h_s, Ai: Ai_sert, Aip: Aip_sert}), h_s, 0)
Lt_limt = sp.limit(Lt_formula.subs({u: t + h_s, Ai: Ai_sert, Aip: Aip_sert}), h_s, 0)
check(Dt_limt.is_finite is not False and not Dt_limt.has(sp.oo, sp.zoo)
      and not Lt_limt.has(sp.oo, sp.zoo),
      "removable limits at u -> t: both D_t^N(u) and L_t^N(u) have finite polynomial limits [sympy]")

# Exact u = -x symbol decomposition (H.35f) and cancellation of +(B_h / x^2) Ai'(-x)^2
wt = x / (x + t)
psi_t = (rt - r0) / t
At_x = wt / x
Bt_x = wt * (1 + wt) / x ** 3
Ct_x = (wt + psi_t) / x ** 2 - rt * wt * (1 + wt) / x ** 3
check(sp.simplify(Dt_formula.subs(u, -x) - (At_x * Ai ** 2 + Bt_x * Ai * Aip + Ct_x * Aip ** 2)) == 0,
      "(H.35f) D_t^N(-x) symbol decomposition exact (r_0 cancels from all remainders) [sympy]")
check(sp.simplify(Lt_formula.subs(u, -x) - ((wt / x ** 2) * Ai + (psi_t / x - rt * wt / x ** 2) * Aip)) == 0,
      "(H.35f) L_t^N(-x) symbol decomposition exact [sympy]")

Lh_sym = (qh / x ** 2) * Ai + (Bh / x - qtilde / x ** 2) * Aip
C_perp_rem = ((qh + Bh) / x ** 2 - sp.expand(Lh_sym ** 2 / Bh).coeff(Aip, 2)) - qh / x ** 2
check(sp.simplify(C_perp_rem - (2 * qtilde / x ** 3 - qtilde ** 2 / (Bh * x ** 4))) == 0,
      "(H.35g)-(H.35h) +(B_h/x^2) Ai'(-x)^2 cancels identically in S_h^perp(-x) [sympy]")

# =============================================================================================
print("\n=== Part B: 300-bit ball enclosures for pre-edge Mellin obstruction (Theorem H.13) ===")
k_tw = arb(2) ** (arb(2) / 3)

# B1: m = 2, N(u) = Ai'(u), y_0 = 2
t1p = arb.airy_ai_zero(1, derivative=1)
t2p = arb.airy_ai_zero(2, derivative=1)
eps_cut = arb(1) / 50
a_cut = t2p + eps_cut
b_cut = t1p - eps_cut
check(a_cut > t2p and b_cut < t1p and a_cut < b_cut,
      "m = 2 interior cutoffs t_2' + 1/50 < t_1' - 1/50 strictly inside (t_2', t_1')")

hull_L = t2p.union(a_cut)
M2_L = abs(hull_L * acb(hull_L).airy()[0].real)
cap_L = (M2_L ** 2) * (eps_cut ** 2) / (t1p - a_cut) * (2 * a_cut).exp()

hull_R = b_cut.union(t1p)
M2_R = abs(hull_R * acb(hull_R).airy()[0].real)
cap_R = (M2_R ** 2) * (eps_cut ** 2) / (b_cut - t2p) * (2 * t1p).exp()

y0 = arb(2)


def f_m2G2(z, _):
    _, aip, _, _ = z.airy()
    return -2 * aip * aip / ((acb(t1p) - z) * (acb(t2p) - z)) * (acb(y0) * z).exp()


I2_lobe = acb.integral(f_m2G2, acb(a_cut), acb(b_cut)).real
I2_tail = acb.integral(f_m2G2, acb(0), acb(6)).real
ub_G2 = k_tw * (-y0 ** 3 / 12).exp() * (I2_lobe + cap_L + cap_R + I2_tail)
check(ub_G2 < arb("-0.061"),
      f"m = 2 (N = Ai'): tilde(-2 G_2)(2i) <= {ub_G2.upper().str(8, radius=False)} < -0.061 < 0")

# B2: m = 3, N_3(u) = u Ai(u) - Ai'(u) (Q + iP = -1 + iu, root -i in C_-), y_0 = 4/5
def N3_arb(xv):
    c_ai, c_aip, _, _ = acb(xv).airy()
    return xv * c_ai.real - c_aip.real


def N3p_arb(xv):
    # d/du [u Ai(u) - Ai'(u)] = (1 - u) Ai(u) + u Ai'(u)
    c_ai, c_aip, _, _ = acb(xv).airy()
    return (1 - xv) * c_ai.real + xv * c_aip.real


def enclose_N3_root(lo_s, hi_s):
    lo, hi = arb(lo_s), arb(hi_s)
    for _ in range(100):
        mid = (lo + hi) / 2
        if N3_arb(lo) * N3_arb(mid) < 0:
            hi = mid
        else:
            lo = mid
    assert N3_arb(lo) * N3_arb(hi) < 0
    return lo.union(hi)


t1_3 = enclose_N3_root("-0.46", "-0.45")
t2_3 = enclose_N3_root("-2.68", "-2.67")
t3_3 = enclose_N3_root("-4.31", "-4.30")

# Certify complete root isolation on [-4.31, +oo):
# (i) On [a_1', +oo), analytic proof gives unique root t_1_3; also verify |N_3'| > 0 on radius-1e-2 root balls
#     and |N_3| > 0 on a 1000-cell subdivision of [t_3_3 + 1e-2, t_2_3 - 1e-2], [t_2_3 + 1e-2, t_1_3 - 1e-2],
#     and [t_1_3 + 1e-2, 0].
rad_iso = arb("1e-2")
iso_ok = bool(N3p_arb((t1_3 - rad_iso).union(t1_3 + rad_iso)) > 0
              and N3p_arb((t2_3 - rad_iso).union(t2_3 + rad_iso)) < 0
              and N3p_arb((t3_3 - rad_iso).union(t3_3 + rad_iso)) > 0)
for seg_a, seg_b, sgn_expect in [
    (arb(t3_3.upper()) + rad_iso, arb(t2_3.lower()) - rad_iso, +1),
    (arb(t2_3.upper()) + rad_iso, arb(t1_3.lower()) - rad_iso, -1),
    (arb(t1_3.upper()) + rad_iso, arb(0), +1),
]:
    M_seg = 1000
    for k_seg in range(M_seg):
        c_a = seg_a + (seg_b - seg_a) * arb(k_seg) / M_seg
        c_b = seg_a + (seg_b - seg_a) * arb(k_seg + 1) / M_seg
        val_cell = sgn_expect * N3_arb(c_a.union(c_b))
        iso_ok &= bool(val_cell > 0)
check(iso_ok, "m = 3 (N = u Ai - Ai'): t_1 > t_2 > t_3 isolated as exact three largest real zeros")

y3 = arb(4) / 5
eps3 = arb(1) / 50


def f_m2G3(z, _):
    ai, aip, _, _ = z.airy()
    n3 = z * ai - aip
    return -2 * n3 * n3 / ((acb(t1_3) - z) * (acb(t2_3) - z) * (acb(t3_3) - z)) * (acb(y3) * z).exp()


def cap_N3(root_iv, side_sign):
    end = root_iv + side_sign * eps3
    hull = root_iv.union(end)
    M_der = abs(N3p_arb(hull))
    dists = [abs(hull - r) for r in (t1_3, t2_3, t3_3) if not r.overlaps(root_iv)]
    return (M_der ** 2) * (eps3 ** 2) / (dists[0] * dists[1]) * (y3 * hull.upper()).exp()


I3_a = acb.integral(f_m2G3, acb(t3_3 + eps3), acb(t2_3 - eps3)).real
I3_b = acb.integral(f_m2G3, acb(t2_3 + eps3), acb(t1_3 - eps3)).real
I3_c = acb.integral(f_m2G3, acb(t1_3 + eps3), acb(6)).real
caps_3 = cap_N3(t3_3, +1) + cap_N3(t2_3, -1) + cap_N3(t1_3, +1)

# Right tail [6, +oo) via proved Wronskian bounds Ai(u) < (2 sqrt(pi))^{-1} u^{-1/4} e^{-2/3 u^{3/2}},
# -Ai'(u) < (2 sqrt(pi))^{-1} (u^{1/4} + (1/4) u^{-5/4}) e^{-2/3 u^{3/2}}:
u6 = arb(6)
pref_6 = ((1 + u6 ** (arb(-1) / 2) + arb(1) / (4 * u6 ** 2)) ** 2) / (2 * arb.pi())
check(pref_6 < 2, "m = 3 Wronskian tail prefactor < 2 on u >= 6")
alpha_tail = arb(4) / 3 * u6.sqrt() - y3
check(alpha_tail > 2, "m = 3 exponential decay rate (4/3) sqrt(6) - 4/5 > 2 on u >= 6")
tail_6 = 2 * (u6 ** (arb(-3) / 2)) * (-6 * alpha_tail).exp() / alpha_tail
ub_G3 = k_tw * (-y3 ** 3 / 12).exp() * (I3_a + I3_b + I3_c + caps_3 + tail_6)
check(ub_G3 < arb("-0.085"),
      f"m = 3 (N = u Ai - Ai'): tilde(-2 G_3)(0.8i) <= {ub_G3.upper().str(8, radius=False)} < -0.085 < 0")

# =============================================================================================
print("\n=== Part C: Proposition E.5 PF.5 [4, +oo) bridge and GT.4a b_tip enclosure ===")
# 1. Verify elementary numeric constants in proof of Proposition E.5(1)
check(arb(2).tanh() > arb("0.9640") and -arb(2).tanh().log() < arb("0.037"),
      "tanh(2) > 0.9640 and -log(tanh 2) < 0.037")
check(1 - arb(4) / arb(4).sinh() > arb("0.8534"), "1 - 4/sinh(4) > 0.8534")
ell_21 = (arb("2.1") / arb("2.1").tanh()).log()
check(ell_21 < arb("0.776") and 18 * (arb("0.776") ** 3) / (16 * arb("0.8534")) < (arb(4) / 5) ** 2,
      "A(x) < 4/5 certified on [2, 2.1]")
check(arb("2.1").log() > arb("0.713")
      and 18 * ((arb("2.1").log() + arb("0.037")) ** 3 / arb("2.1") ** 4) / arb("0.8534") < (arb(4) / 5) ** 2,
      "A(x) < 4/5 certified on [2.1, +oo)")
x_L4 = arb("54.5")
check(x_L4 / x_L4.tanh() < arb(4).exp(), "54.5 coth(54.5) < e^4, so L >= 4 implies x(L) > 54.5")
A2_L4 = 18 * ((x_L4.log() + arb("1e-45")) ** 3 / x_L4 ** 4) / (1 - 2 * x_L4 / (2 * x_L4).sinh())
check(A2_L4 < arb("0.012") ** 2 and 1 - arb("0.012") > arb(7) / 8,
      f"sup_(L >= 4) A(x(L)) <= {A2_L4.sqrt().upper().str(6, radius=False)} < 0.012, margin > 175/256")

# Also directly cover x in [2, e^{16}] (L from about 0.73 to about 16)
grid_x = [arb(2)]
step = 1 + arb(1) / 50
X_TOP = arb(16).exp()
while grid_x[-1] < X_TOP:
    grid_x.append(grid_x[-1] * step)
max_A_bridge = arb(0)
for k_g in range(len(grid_x) - 1):
    xb = grid_x[k_g].union(grid_x[k_g + 1])
    Lb = (xb / xb.tanh()).log()
    etab = arb(3) / (2 * xb * xb) * (1 - 2 * xb / (2 * xb).sinh())
    Ab = ((3 * Lb / (xb * xb)) ** 3 / etab).sqrt()
    if Ab.upper() > max_A_bridge.upper():
        max_A_bridge = Ab.upper()
check(max_A_bridge < arb("0.8"),
      f"direct ball covering of x in [2, e^16] ({len(grid_x)-1} cells, covering L in [0.73, 16]): sup A <= {max_A_bridge.str(6, radius=False)} < 0.8")

# 2. 300-bit enclosure of GT.4a b_tip(kappa_spline) at (p, lam, gam, R) = (3/4, 1, 1, 5/2)
cs = (arb.pi() ** 2 / 3) ** (arb(1) / 3)
beta1 = arb.pi() ** 2 / cs
a1 = arb.airy_ai_zero(1)
a1p = arb.airy_ai_zero(1, derivative=1)
a2 = arb.airy_ai_zero(2)
check(arb(3) / 4 < a1 - a2, "v_0 = 3/4 < a_1 - a_2 and R = 5/2 > max(2, 4/3) = 2 in O.11y")
c1_sq = 1 / (a1 - a1p) ** 2
Jp = arb(40) / (9 * arb(3).sqrt())
slope_btip = 1 / (2 * beta1)
const_btip = (-1 / (2 * cs) + (arb(5) / 2) * (-a1p - c1_sq) + Jp + (1 + c1_sq) / 2) / beta1
check(slope_btip > arb("0.07534650") and slope_btip < arb("0.07534651")
      and const_btip > arb("0.62202518") and const_btip < arb("0.62202519"),
      f"b_tip(kappa_spline) = {slope_btip.str(10, radius=False)} * kappa_spline + {const_btip.str(10, radius=False)}")

# =============================================================================================
print("\n=== Part D: Numerical cross-check against 25000 Neumann modes [numerical evidence] ===")
_, aip_z, ai_at_aip, _ = ai_zeros(25000)
E_n = -aip_z
b0_n = np.sign(ai_at_aip) / np.sqrt(E_n)
r0_f = airy(0.0)[0] / airy(0.0)[1]
for u_v, t_v in [(-2.7, 3.5), (float(aip_z[2]), 1.5)]:
    ai_u, aip_u, _, _ = airy(u_v)
    rt_v = airy(t_v)[0] / airy(t_v)[1]
    den = u_v + E_n
    with np.errstate(divide="ignore", invalid="ignore"):
        ell_v = np.where(np.abs(den) < 1e-10, np.sqrt(E_n) * np.abs(ai_at_aip), -b0_n * aip_u / den)
    Dt_sp = float(np.sum((E_n / (E_n + t_v)) * (ell_v ** 2) / (E_n ** 2)))
    Dt_cl = float(Dt_formula.subs({u: u_v, t: t_v, r0: r0_f, rt: rt_v, Ai: ai_u, Aip: aip_u}))
    check(abs(Dt_sp - Dt_cl) < 1e-12,
          f"[numerical evidence] 25000-mode D_t^N({u_v:.4f}) matches closed form to {abs(Dt_sp - Dt_cl):.2e}")

print("\nALL PASS" if ok_all else "\nSOME CHECK FAILED", flush=True)
sys.exit(0 if ok_all else 1)
