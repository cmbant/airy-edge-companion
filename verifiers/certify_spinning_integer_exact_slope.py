#!/usr/bin/env python3
"""Arb ball-arithmetic certificate for Lemma K.4(3) of the integer-spin chain
(paper/spinning_integer_exact_slope.tex; used by paper/spinning_integer_liouville.tex).

For the exact spinless leading slope kappa_* = 4*asinh(1)^2/pi^2 = 0.314833044295...
and ALL kappa in [kappa_* - 1e-4, kappa_*], it certifies 12 C1_new < 0 on the intermediate
spin range Delta in [3.8e-3, 7.2e-2]:

  Check 1: algebraic identities and the local continuation check (also run by
           certify_spinning_integer_small_delta.py, which imports this module).
  Check 5: Regime 4 (Delta in [3.8e-3, 7.2e-2]): contiguous pure-phi_3 boxes (M4b, M3, M2, M1)
           with angular concavity and radial chord bounds; no angular or slit-radial grids.
           CERT_POLY_LEGACY=0 selects the alternative seven-box implementation;
           the twenty-box implementation remains the default.

The adjacent range Delta in [5.0e-5, 3.8e-3] (Lemma K.4(2)) is certified in exact rational
arithmetic by verify_spinning_integer_pf_unregularized.py, and Delta <= 5e-5 by
certify_spinning_integer_small_delta.py. The check numbering is kept so that the log
lines match the references in the text and in verify_spinning_integer_liouville.py.
Low-level interval helpers live in spinning_integer_arb_lib.py.
Use CERT_PROCS=<n> to override worker count (default: min(8, cpu_count)).
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import sympy as sp
from flint import acb, arb, ctx

if not __debug__:
    raise SystemExit("FAIL: run without python -O (assertions are the certificate checks)")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import spinning_integer_arb_lib as H
import spinning_integer_poly_envelopes as P

POLY_LEGACY = os.environ.get('CERT_POLY_LEGACY', '1') == '1'

CERT_PROCS = int(os.environ.get("CERT_PROCS", min(8, os.cpu_count() or 1)))


# ---------------------------------------------------------------------------
# Embedded exact multiplier coefficient tables (decimal strings -> exact arb)
# ---------------------------------------------------------------------------


M4B_STR = [
    ["-278.8295", "608.6484", "-810.6992", "678.6664", "-284.3871", "-62.3742",
     "142.2902", "0.0", "-144.2910", "161.5364", "-86.7329", "21.6267"],
    ["-12.9842", "-4.2415", "0.5282", "0.0", "-12.5360", "10.0312",
     "0.0", "-9.9078", "0.0", "2.2964", "4.7596", "-5.0890"],
]



def consts():
    pi = arb.pi()
    xi_s = arb(1).asinh() / pi
    k_s = 4 * xi_s * xi_s
    k_lo = k_s - arb("1e-4")
    g1 = arb(2).sqrt() / xi_s
    c2m = arb(1728).log() / 8
    return pi, xi_s, k_s, k_lo, g1, c2m


def to_arb_mat(mat_s):
    return [[arb(s) for s in row] for row in mat_s]


# ---------------------------------------------------------------------------
# Core Arb & automatic-differentiation utilities
# ---------------------------------------------------------------------------
def mono_inc(f, iv):
    return f(iv.lower()).union(f(iv.upper()))


def mono_dec(f, iv):
    return f(iv.upper()).union(f(iv.lower()))


def s_of_u_scalar(u):
    pi = arb.pi()
    th = (pi * u).tanh()
    s2 = arb(1) / ((pi * u).cosh() ** 2)
    return th / (1 + s2).sqrt()


def r_star_scalar(u):
    pi = arb.pi()
    e2 = (-2 * pi * u).exp()
    ash = pi * u + ((1 + e2 + (1 + 6 * e2 + e2 * e2).sqrt()) / 2).log()
    return 2 * ash / (u * u + arb("0.25"))


def safe_sqrt_Q4(re_p, im_p):
    M_p = H.arb_nonneg_sqrt(H.arb_sq(re_p) + H.arb_sq(im_p))
    if re_p.upper() < 0:
        im_sq = -H.arb_nonneg_sqrt((M_p - re_p) / 2)
        re_sq = (-im_p) / (-2 * im_sq)
    elif re_p.lower() > 0:
        re_sq = H.arb_nonneg_sqrt((M_p + re_p) / 2)
        im_sq = im_p / (2 * re_sq)
    else:
        assert im_p.upper() <= 0, f"safe_sqrt_Q4 expected im_p <= 0, got {im_p}"
        re_sq = H.arb_nonneg_sqrt((M_p + re_p) / 2)
        im_sq = -H.arb_nonneg_sqrt((M_p - re_p) / 2)
    return acb(re_sq, im_sq)


class J1:
    """Complex 1st-order automatic-differentiation jet (v, d)."""
    __slots__ = ("v", "d")

    def __init__(self, v, d=None):
        self.v = v if isinstance(v, acb) else acb(v)
        self.d = acb(0) if d is None else (d if isinstance(d, acb) else acb(d))

    def __add__(self, o):
        return J1(self.v + o.v, self.d + o.d) if isinstance(o, J1) else J1(self.v + o, self.d)

    def __radd__(self, o):
        return J1(o + self.v, self.d)

    def __sub__(self, o):
        return J1(self.v - o.v, self.d - o.d) if isinstance(o, J1) else J1(self.v - o, self.d)

    def __rsub__(self, o):
        return J1(o - self.v, -self.d)

    def __neg__(self):
        return J1(-self.v, -self.d)

    def __mul__(self, o):
        if isinstance(o, J1):
            return J1(self.v * o.v, self.v * o.d + self.d * o.v)
        return J1(self.v * o, self.d * o)

    def __rmul__(self, o):
        return J1(o * self.v, o * self.d)

    def __truediv__(self, o):
        if isinstance(o, J1):
            return J1(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))
        return J1(self.v / o, self.d / o)

    def __rtruediv__(self, o):
        return J1(o / self.v, -o * self.d / (self.v * self.v))

    def exp(self):
        e = self.v.exp()
        return J1(e, e * self.d)

    def sqrt(self):
        s = self.v.sqrt()
        return J1(s, self.d / (2 * s))


def edge_A_shift_params(u0_iv, D_lo, D_hi):
    """Exact A-shift parameters (K4) enclosing ALL kappa in [kappa_* - 1e-4, kappa_*] with delta <= Delta."""
    pi, xi_s, k_s, _, _, _ = consts()
    lam_hi = arb(1).min(arb("1e-4") / D_lo) if D_lo > 0 else arb(1)
    lam_iv = arb(0).union(lam_hi)
    D_iv = D_lo.union(D_hi)
    t_hi = ((2 + lam_hi) * D_hi).upper()
    b_lo = H.arb_nonneg_sqrt((k_s - t_hi) / 4)
    b_iv = b_lo.union(xi_s)
    fp_abs = (pi * (pi * b_iv).sinh() * (pi * b_iv).cosh()) / (4 * b_iv)
    gamma_iv = (2 + lam_iv) * fp_abs
    gD2 = (gamma_iv * D_iv / 2).max(arb(0))
    sq1 = H.arb_nonneg_sqrt(arb(1) - gD2)
    sh0 = mono_inc(lambda u: (pi * u).sinh(), u0_iv)
    shA = sh0 * sq1
    uA_iv = ((shA.lower()).asinh() / pi).union((shA.upper()).asinh() / pi)
    sh_mid_sq = H.arb_sq(shA).union(H.arb_sq(sh0))
    du_iv = (gamma_iv / (2 * pi)) * sh0 / ((1 + sq1) * (1 + sh_mid_sq).sqrt())
    du2_iv = (u0_iv + uA_iv) * du_iv
    pL, vL = H.bL_box(uA_iv.lower(), uA_iv.upper(), D_lo, D_hi)
    uA2 = H.arb_sq(uA_iv)
    vL2 = H.arb_sq(vL)
    u02 = H.arb_sq(u0_iv)
    den = (1 + 2 * vL) * (uA2 + vL2)
    dv = (2 * vL2) / den
    D_lin = (2 * dv * (u02 * (1 + 4 * vL + 8 * vL2) + vL2) - (1 + 2 * vL) * du2_iv) / den
    tan_dth_per_D = (du_iv - (4 * vL2 * u0_iv) / (uA2 + vL2)) / (2 * (vL2 + u0_iv * uA_iv))
    x_bound = (abs(tan_dth_per_D) * D_hi).upper()
    omega_th = tan_dth_per_D * (arb(1) / (1 + x_bound * x_bound)).union(arb(1))
    cq_fac = 4 * (u02 + arb("0.25")) * (H.arb_sq(pL) + vL2)
    return D_lin, omega_th, cq_fac, pL, vL


def exact_sinc(x_iv):
    a, b = abs(x_iv.lower()), abs(x_iv.upper())
    x_hi = a.max(b)
    assert x_hi <= arb("3.1"), f"exact_sinc monotonicity requires |x| <= 3.1, got {x_hi}"
    if x_iv.lower() <= 0 <= x_iv.upper():
        x_lo = arb(0)
    else:
        x_lo = a.min(b)
    s_lo = (x_hi.sin() / x_hi).lower() if x_hi > 0 else arb(1)
    s_hi = (x_lo.sin() / x_lo).upper() if x_lo > 0 else arb(1)
    return s_lo.union(s_hi)

def one_m_exp_over_w(w):
    wa = abs(w).upper()
    rb = (wa ** 5) * wa.exp() / 720
    rem = acb((-rb).union(rb), (-rb).union(rb))
    return acb(1) - w * (arb(1) / 2 - w * (arb(1) / 6 - w * (arb(1) / 24 - w * (arb(1) / 120)))) + rem

class C1t:
    """Cancellation-free asymptotic complex representation r + i * t * i1 (with real r, i1)."""
    __slots__ = ("r", "i1", "t2")

    def __init__(self, r, i1, t2):
        self.r, self.i1, self.t2 = r, i1, t2

    def __add__(self, o):
        return C1t(self.r + o.r, self.i1 + o.i1, self.t2)

    def __sub__(self, o):
        return C1t(self.r - o.r, self.i1 - o.i1, self.t2)

    def __mul__(self, o):
        return C1t(self.r * o.r - self.t2 * self.i1 * o.i1, self.r * o.i1 + self.i1 * o.r, self.t2)

    def __truediv__(self, o):
        den = o.r * o.r + self.t2 * o.i1 * o.i1
        return C1t((self.r * o.r + self.t2 * self.i1 * o.i1) / den, (self.i1 * o.r - self.r * o.i1) / den, self.t2)

    def scale(self, c):
        return C1t(c * self.r, c * self.i1, self.t2)

def exp_neg_C1t_scaled(r_part, i_part, t_iv, t2):
    er = (-r_part * t2).exp()
    x = i_part * t2 * t_iv
    return C1t(er * x.cos(), -er * i_part * t2 * exact_sinc(x), t2)

def one_m_exp_C1t_over_t2(a_r, a_i1, t_iv, t2):
    er = (-a_r * t2).exp()
    x = a_i1 * t2 * t_iv
    r_p = a_r * one_m_exp_over_w(acb(a_r * t2)).real + er * (H.arb_sq(a_i1 * t2) / 2) * H.arb_sq(exact_sinc(x / 2))
    i1_p = er * a_i1 * exact_sinc(x)
    return C1t(r_p, i1_p, t2)


def check_1_symbolic_identities():
    """Exact SymPy identities (K4)-(K5), (K11), (K16)-(K17) and the local continuation diagnostic."""
    t0 = time.time()
    ctx.dps = 30
    pi, _, k_s, _, _, _ = consts()

    # 1a. Exact SymPy algebraic identities (K4), (K5), (K11), (K16), (K17), (K19):
    u0, uA, vL, D, du, du2 = sp.symbols("u0 uA vL D du du2", positive=True)
    # Substitute D = (1 - 2*vL)*(1 + 2*vL)*(uA^2 + vL^2) / (4*vL^2), du2 = (u0^2 - uA^2)/D:
    D_expr = (1 - 2 * vL) * (1 + 2 * vL) * (uA ** 2 + vL ** 2) / (4 * vL ** 2)
    hat_alpha = 16 * vL ** 3 * (u0 ** 2 + sp.Rational(1, 4)) / ((1 + 2 * vL) * (uA ** 2 + vL ** 2))
    dv_sym = 2 * vL ** 2 / ((1 + 2 * vL) * (uA ** 2 + vL ** 2))
    du2_expr = (u0 ** 2 - uA ** 2) / D_expr
    D_lin_sym = (2 * dv_sym * (u0 ** 2 * (1 + 4 * vL + 8 * vL ** 2) + vL ** 2) - (1 + 2 * vL) * du2_expr) / ((1 + 2 * vL) * (uA ** 2 + vL ** 2))
    assert sp.simplify((1 - hat_alpha) / D_expr - D_lin_sym) == 0, "SymPy (K4) D_lin failed"

    pL = uA / (2 * vL)
    # Note theta_* - theta_0 = atan(-pL/vL) - atan(-2*u0) = atan((2*u0 - pL/vL)/(1 + 2*u0*pL/vL)):
    tan_dth_exact = (2 * u0 - pL / vL) / (1 + 2 * u0 * pL / vL)
    rhs_dth = ((u0 - uA) / D_expr - 4 * vL ** 2 * u0 / (uA ** 2 + vL ** 2)) / (2 * (vL ** 2 + u0 * uA))
    assert sp.simplify(tan_dth_exact / D_expr - rhs_dth) == 0, "SymPy (K4) tan_dth failed"
    # Verify Bromwich quadratic factor (K3): (2*vL*(u0^2+1/4)/(uA^2+1/4)) * (2*(uA^2+1/4)*(pL^2+vL^2)/vL) = 4*(u0^2+1/4)*(pL^2+vL^2):
    assert sp.simplify((2 * vL * (u0 ** 2 + sp.Rational(1, 4)) / (uA ** 2 + sp.Rational(1, 4))) * (2 * (uA ** 2 + sp.Rational(1, 4)) * (pL ** 2 + vL ** 2) / vL) - 4 * (u0 ** 2 + sp.Rational(1, 4)) * (pL ** 2 + vL ** 2)) == 0

    # (K5) slit quadratic identity:
    sX, t_s = sp.symbols("sX t_s", positive=True)
    u_s = 2 * (2 * sX * t_s + t_s ** 2)
    assert sp.simplify(4 * sp.pi * t_s - sp.pi * u_s / (sX + t_s) - 2 * sp.pi * t_s ** 2 / (sX + t_s)) == 0, "SymPy (K5) failed"

    # (K11) end-cap cancellation:
    R_s, y_s = sp.symbols("R_s y_s", real=True)
    assert sp.simplify((sp.pi * (1 - 2 * y_s) + 2 * sp.I * sp.pi * R_s) / (R_s + sp.I * y_s) - 2 * sp.I * sp.pi - sp.pi / (R_s + sp.I * y_s)) == 0, "SymPy (K11) failed"

    # (K16)-(K17) partial-fraction identities:
    q, qs, w, g1s, As = sp.symbols("q qs w g1s As")
    H_t = lambda x: As * (w * x / (1 - w * x) - w * x / (1 - w * qs) ** 2)
    assert sp.simplify((H_t(q) - H_t(qs)) - As * (w * (q - qs) / (1 - w * qs)) ** 2 / (1 - w * q)) == 0, "SymPy (K16) failed"
    gt_s = g1s - As * w / (1 - w * qs) ** 2
    assert sp.simplify(g1s * (q - qs) + (H_t(q) - H_t(qs)) - (gt_s * (q - qs) + As * w * q / (1 - w * q) - As * w * qs / (1 - w * qs))) == 0, "SymPy (K17) failed"

    # 1c. Local continuation diagnostic against direct acb evaluation at b = 1 + 1e-9i (slit) and b = 1 + (0.5-1e-9)i (edge):
    for lbl, bb in [("slit", acb(1, arb("1e-9"))), ("edge", acb(1, arb("0.5") - arb("1e-9")))]:
        w_b = (pi * bb).sinh()
        ch_b = (pi * bb).cosh()
        ze_b = safe_sqrt_Q4((1 - w_b * w_b).real, (1 - w_b * w_b).imag) / ch_b
        assert ze_b.imag.upper() < 0
        F_b = 2 * (-acb(0, 1) * (acb(0, 1) * w_b + safe_sqrt_Q4((1 - w_b * w_b).real, (1 - w_b * w_b).imag)).log()) / bb
        if lbl == "slit":
            F_form = acb(pi, 2 * (pi.sinh()).acosh())
            assert abs(F_b - F_form).upper() < arb("1e-6"), (F_b, F_form)
        else:
            rs1 = r_star_scalar(arb(1))
            F_form = acb(rs1 / 2, rs1)
            assert abs(F_b - F_form).upper() < arb("1e-6"), (F_b, F_form)

    print(
        f"[Check 1] PASS in {time.time() - t0:.2f}s | algebraic identities and local continuation check | "
        "(no Taylor bound: c_quad = 58.8 is K.4a(1))",
        flush=True,
    )


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# CHECK 5: Regime 4 ([3.8e-3, 7.2e-2]), 20 boxes across ALL kappa in [k_lo, k_*]
# ---------------------------------------------------------------------------
def _plain_quadratic_bound(d0, d1, linear, constant):
    """Global K.4a/plain-global quadratic comparison plus linear costs.

    Inputs d0,d1 enclose exact Delta endpoints; linear and constant
    are upper bounds for the multiplier contribution.
    """
    def quad(a, b, ell, k, c):
        ell = (ell + linear).upper()
        c = (c + constant).upper()
        q = lambda x: (ell*x-k*x*x+c).upper()
        v = q(a).max(q(b))
        vertex = ell/(2*k)
        if not (vertex.upper() < a.lower() or vertex.lower() > b.upper()):
            v = v.max((ell*ell/(4*k)+c).upper())
        return v.upper()

    split = arb("0.004")
    vals = []
    if d0.lower() <= split.upper():
        vals.append(quad(d0, d1.min(split), arb("4.356"), arb("58.8"), arb(0)))
    if d1.upper() >= split.lower():
        vals.append(quad(d0.max(split), d1, arb("4.3296"), arb("55.5"), arb("0.0000528")))
    assert vals
    v = vals[0]
    for a in vals[1:]:
        v = v.max(a)
    return v.upper()


def _cert_regime4_box(args):
    """Parallel worker for one Regime 4 pure-phi_3 box across ALL kappa in [kappa_* - 1e-4, kappa_*]."""
    name, coeffs_s, scale_by_Delta, d0_s, d1_s, ds_e = args
    ctx.dps = 20
    pi, _, k_s, k_lo, _, c2m = consts()
    A_arb = to_arb_mat(coeffs_s)
    D_lo, D_hi = arb(d0_s), arb(d1_s)
    delta_arb = arb(H.DELTA_PHI_STR)

    bt_hi = H.arb_nonneg_sqrt((k_s - 2 * D_lo) / 4)
    bt_lo = H.arb_nonneg_sqrt((k_lo - 2 * D_hi) / 4)
    A_lo = (pi * bt_lo).sinh() ** 2
    A_hi = (pi * bt_hi).sinh() ** 2
    scale_hi = D_hi if scale_by_Delta else arb(1)
    K = len(A_arb)

    # 1. Non-monotone edge bins (Lemma K.3): uniform s-grid to 0.96 + fine u-grid to u = 1.45 (s ~ 0.9998):
    ds_step = arb(ds_e)
    u_step = 0.005 if POLY_LEGACY else 0.0025
    s_split = arb("0.96")
    n_e = int(float((s_split / ds_step).upper())) + 1
    s_pts = [s_split * j / n_e for j in range(n_e + 1)]
    A_mid = (A_lo + A_hi) / 2
    u_start = float((s_split * ((1 + A_mid) / (1 - s_split * s_split)).sqrt()).asinh() / pi)
    u_cur = u_start + u_step
    while u_cur <= 1.45:
        sh_u = (pi * arb(str(round(u_cur, 5)))).sinh()
        s_val = (sh_u / (sh_u * sh_u + 1 + A_mid).sqrt()).mid()
        if s_val > s_pts[-1]:
            s_pts.append(s_val)
        u_cur += u_step
    E_ubs = []
    radial_cells = 0
    W_edge_max = arb(0)
    for j in range(len(s_pts) - 1):
        s_lo, s_hi = s_pts[j], s_pts[j + 1]
        u_lo = (s_lo * ((1 + A_lo) / (1 - s_lo * s_lo)).sqrt()).asinh() / pi if s_lo > 0 else arb(0)
        u_hi = (s_hi * ((1 + A_hi) / (1 - s_hi * s_hi)).sqrt()).asinh() / pi
        g_list = H.eval_g_mv_s(A_arb, s_lo, s_hi, delta_arb)
        W_e_unit = sum(abs(g).upper() for g in g_list)
        W_e_abs = (W_e_unit * D_hi).upper() if scale_by_Delta else W_e_unit
        W_edge_max = W_edge_max.max(W_e_abs)
        if POLY_LEGACY:
            ub = H.edge_ub_box(g_list, u_lo, u_hi, D_lo, D_hi, scale_by_Delta)
        else:
            p_L, v_L = H.bL_box(u_lo, u_hi, D_lo, D_hi)
            tol = arb("0.006" if scale_by_Delta else "0.00015")
            ub, n_radial = P.edge_envelope(g_list, u_lo.union(u_hi), p_L, v_L,
                                           D_lo.union(D_hi), scale_by_Delta, tol)
            radial_cells += n_radial
        if scale_by_Delta:
            c2_bound = ((W_e_abs - c2m) / D_hi).upper() if W_e_abs <= c2m else arb("1e9")
            ub = ub.max(c2_bound)
        else:
            ub = ub.max((W_e_abs - c2m).upper())
        E_ubs.append(ub)
    s_tail_lo = s_pts[-1]
    g_tail = H.eval_g_mv_s(A_arb, s_tail_lo, arb(1), delta_arb)
    W_tail_unit = sum(abs(g).upper() for g in g_tail)
    W_tail_abs = (W_tail_unit * D_hi).upper() if scale_by_Delta else W_tail_unit
    W_edge_max = W_edge_max.max(W_tail_abs).upper()
    assert W_edge_max < c2m, f"{name} [{d0_s},{d1_s}] W_edge_max={W_edge_max} >= c2m"
    E_ubs.append(W_tail_unit)
    s_pts.append(arb(1))
    assert s_pts[0] == 0 and s_pts[-1] == 1 and all(s_pts[i] < s_pts[i + 1] for i in range(len(s_pts) - 1))
    edge_int_raw = ((2 / pi) * sum((s_pts[i + 1] - s_pts[i]) * E_ubs[i] for i in range(len(E_ubs)))).upper()

    # 2. Non-monotone slit bins (Lemma K.3):
    v1 = arb("0.01")
    z_tip = acb(0, -arb(0).union(v1))
    tau_tip = (z_tip - 1) / (z_tip + 1)
    C_tip = []
    for row in A_arb:
        p = acb(row[-1])
        for c in reversed(row[:-1]):
            p = p * tau_tip + c
        C_tip.append((abs(p) / (delta_arb ** 3)).upper())
    x_v1_hi = (((A_hi + v1 * v1) / (1 - v1 * v1)).sqrt()).asinh() / pi
    s_tip_hi = (x_v1_hi * x_v1_hi + D_hi).upper()
    th_tip = (pi / (s_tip_hi + arb("0.05")).sqrt()).lower()
    W_tip_abs = (scale_hi * (v1 ** 3) * sum(C_tip)).upper()
    f_010_lo = (4 * pi * ((s_tip_hi + arb("0.05")).sqrt() - s_tip_hi.sqrt())).lower()
    assert W_tip_abs <= f_010_lo
    c_tip_abs = (scale_hi * sum(C_tip[k] * (-(k + 1) * th_tip).exp() for k in range(K))).upper()

    v_mid_split = arb("0.12")
    v_top = arb("0.9996")
    v_pts = [v1]
    n_geom = 36 if POLY_LEGACY else 72
    ratio_g = (v_mid_split / v1) ** (arb(1) / n_geom)
    for j in range(1, n_geom):
        v_pts.append((v1 * (ratio_g ** j)).mid())
    v_pts.append(v_mid_split)
    th_start = v_mid_split.asin()
    th_end = v_top.asin()
    n_sin = 220 if POLY_LEGACY else 440
    for j in range(1, n_sin + 1):
        v_pts.append((th_start + (th_end - th_start) * j / n_sin).sin().mid())
    v_pts[-1] = v_top

    S_ubs = []
    for j in range(len(v_pts) - 1):
        v_lo, v_hi = v_pts[j], v_pts[j + 1]
        x_lo = (((A_lo + v_lo * v_lo) / (1 - v_lo * v_lo)).sqrt()).asinh() / pi
        x_hi = (((A_hi + v_hi * v_hi) / (1 - v_hi * v_hi)).sqrt()).asinh() / pi
        g_list = H.eval_g_mv_v(A_arb, v_lo, v_hi, delta_arb)
        if POLY_LEGACY:
            S_ubs.append(H.slit_ub_box([g * scale_hi for g in g_list], x_lo, x_hi, D_lo, D_hi).max(arb(0)))
        else:
            S_ubs.append(P.slit_envelope([g * scale_hi for g in g_list], x_hi, D_hi).max(arb(0)))
    g_st = H.eval_g_mv_v(A_arb, v_top, arb(1), delta_arb)
    S_ubs.append((scale_hi * sum(abs(g).upper() for g in g_st)).upper())
    v_pts.append(arb(1))
    slit_int_abs = ((c_tip_abs * v1 * v1) / pi + (2 / pi) * sum((1 / v_pts[j] - 1 / v_pts[j + 1]) * S_ubs[j] for j in range(len(S_ubs)))).upper()

    # 3. 12 C_1^(new) upper bound (using Check 1b partial_{b_t}[12 C1_orig] > 0 => C1_orig(k) <= C1_orig(k_*)):
    n_sub_orig = 16 if POLY_LEGACY else 32
    c1_orig_ub = arb("-1e9")
    c1_new_ub = arb("-1e9")
    if not POLY_LEGACY:
        # The exact global curvature certificate is checked once in main.
        # K.4a gives f''<-117.6 on [0,.004]; the global check gives
        # f''<-111 and d0<4.356 on [0,.072].
        c1_orig_ub = _plain_quadratic_bound(D_lo, D_hi, arb(0), arb(0))
        if scale_by_Delta:
            assert edge_int_raw < 0
            mult_slope = (edge_int_raw + slit_int_abs / D_hi).upper()
            c1_new_ub = _plain_quadratic_bound(D_lo, D_hi, mult_slope, arb(0))
        else:
            c1_new_ub = _plain_quadratic_bound(D_lo, D_hi, arb(0),
                                                (edge_int_raw+slit_int_abs).upper())
    elif scale_by_Delta:
        assert edge_int_raw < 0
        mult_slope = (edge_int_raw + slit_int_abs / D_hi).upper()
        for m in range(n_sub_orig):
            da = D_lo + (D_hi - D_lo) * m / n_sub_orig
            db = D_lo + (D_hi - D_lo) * (m + 1) / n_sub_orig
            a0_s, a1_s = H.arb_12C1_orig_affine_ub(da, db, k_s)
            c1_orig_ub = c1_orig_ub.max(a0_s).max((a0_s + a1_s * (db - da)).upper())
            c1_new_ub = c1_new_ub.max((a0_s + mult_slope * da).upper()).max((a0_s + a1_s * (db - da) + mult_slope * db).upper())
        E_quad_ub = ((2 / pi) * D_hi * sum(((s_pts[i + 1] ** 3 - s_pts[i] ** 3) / 3) * (-E_ubs[i]).max(arb(0)) for i in range(len(E_ubs)))).upper()
        E_abs = [((e * D_lo).upper() if e <= 0 else (e * D_hi).upper()) for e in E_ubs]
    else:
        for m in range(n_sub_orig):
            da = D_lo + (D_hi - D_lo) * m / n_sub_orig
            db = D_lo + (D_hi - D_lo) * (m + 1) / n_sub_orig
            a0_s, a1_s = H.arb_12C1_orig_affine_ub(da, db, k_s)
            c1_orig_ub = c1_orig_ub.max(a0_s).max((a0_s + a1_s * (db - da)).upper())
        c1_new_ub = (c1_orig_ub + edge_int_raw + slit_int_abs).upper()
        E_quad_ub = ((2 / pi) * sum(((s_pts[i + 1] ** 3 - s_pts[i] ** 3) / 3) * (-E_ubs[i]).max(arb(0)) for i in range(len(E_ubs)))).upper()
        E_abs = E_ubs
    assert c1_new_ub.is_finite() and c1_new_ub < 0, f"{name} [{d0_s},{d1_s}] c1_new_ub={c1_new_ub}"
    # Constants used by the Lean field SpinZEnclosures.k3_cover (c_box >= 8.3e-6 and the W_abs caps).
    # Every comparison is an arb comparison, true only if the whole ball (its upper endpoint) satisfies it.
    assert c1_new_ub < arb("-8.3e-6"), f"{name} [{d0_s},{d1_s}] c_box: c1_new_ub={c1_new_ub}"
    # W_edge_max = sup_s sum_r |g_r(-i/s)| of the total symbol; for Delta-scaled symbols it is the value at
    # Delta = D_hi, and W(Delta) <= (Delta/D_hi) W_edge_max there.  k3_cover: W_abs <= 0.925 (Delta <= 0.0125)
    # or 0.76 (Delta > 0.0125) and W_abs <= 9.25 sqrt(Delta) (Delta <= 0.0125) or 5.8 sqrt(Delta) (else).
    # A box with D_hi <= 0.0125 only meets the first case; any other box is held to the stricter second caps.
    low_case = Fraction(d1_s) <= Fraction("0.0125")
    w_cap = arb("0.925") if low_case else arb("0.76")
    r_cap = arb("9.25") if low_case else arb("5.8")
    # Scaled: W(Delta)/sqrt(Delta) <= sqrt(Delta) W_edge_max / D_hi <= W_edge_max / sqrt(D_hi).
    # Unscaled: W(Delta)/sqrt(Delta) <= W_edge_max / sqrt(D_lo).
    w_ratio = W_edge_max / (D_hi.sqrt() if scale_by_Delta else D_lo.sqrt())
    assert W_edge_max < w_cap, f"{name} [{d0_s},{d1_s}] W_abs cap: We={W_edge_max}"
    assert w_ratio < r_cap, f"{name} [{d0_s},{d1_s}] W_abs/sqrt(Delta) cap: {w_ratio}"
    if not POLY_LEGACY:
        print(f"  {name} [{d0_s},{d1_s}]: {radial_cells} radial intervals, zero angle/slit-radial cells", flush=True)
    return name, d0_s, d1_s, float(c1_new_ub), float(c1_orig_ub), float(W_edge_max)


def check_5_regime4_boxes(pool):
    t0 = time.time()
    schedule = [
        ("M4b", M4B_STR, True, "3.8e-3", "4.1e-3", "0.0012"),
        ("M4b", M4B_STR, True, "4.1e-3", "4.4e-3", "0.0012"),
        ("M4b", M4B_STR, True, "4.4e-3", "4.8e-3", "0.0014"),
        ("M4b", M4B_STR, True, "4.8e-3", "5.2e-3", "0.0014"),
        ("M4b", M4B_STR, True, "5.2e-3", "6.0e-3", "0.0022"),
        ("M4b", M4B_STR, True, "6.0e-3", "7.5e-3", "0.0024"),
        ("M3", H.M3_COEFFS, True, "7.5e-3", "8.7e-3", "0.0028"),
        ("M3", H.M3_COEFFS, True, "8.7e-3", "1.0e-2", "0.0028"),
        ("M3", H.M3_COEFFS, True, "1.0e-2", "1.25e-2", "0.0032"),
        ("M2", H.M2_COEFFS, True, "1.25e-2", "1.6e-2", "0.0040"),
        ("M2", H.M2_COEFFS, True, "1.6e-2", "2.1e-2", "0.0045"),
        ("M1", H.M1_COEFFS, False, "2.1e-2", "2.3e-2", "0.0055"),
        ("M1", H.M1_COEFFS, False, "2.3e-2", "2.5e-2", "0.0055"),
        ("M1", H.M1_COEFFS, False, "2.5e-2", "2.8e-2", "0.0055"),
        ("M1", H.M1_COEFFS, False, "2.8e-2", "3.5e-2", "0.0060"),
        ("M1", H.M1_COEFFS, False, "3.5e-2", "4.2e-2", "0.0060"),
        ("M1", H.M1_COEFFS, False, "4.2e-2", "4.8e-2", "0.0070"),
        ("M1", H.M1_COEFFS, False, "4.8e-2", "5.5e-2", "0.0080"),
        ("M1", H.M1_COEFFS, False, "5.5e-2", "6.3e-2", "0.0080"),
        ("M1", H.M1_COEFFS, False, "6.3e-2", "7.2e-2", "0.0080"),
    ]
    if not POLY_LEGACY:
        schedule = [
            ("M4b", M4B_STR, True, "3.8e-3", "5.2e-3", "0.0012"),
            ("M4b", M4B_STR, True, "5.2e-3", "7.5e-3", "0.0012"),
            ("M3", H.M3_COEFFS, True, "7.5e-3", "1.25e-2", "0.0018"),
            ("M2", H.M2_COEFFS, True, "1.25e-2", "2.1e-2", "0.0025"),
            ("M1", H.M1_COEFFS, False, "2.1e-2", "2.5e-2", "0.0055"),
            ("M1", H.M1_COEFFS, False, "2.5e-2", "3.5e-2", "0.0060"),
            ("M1", H.M1_COEFFS, False, "3.5e-2", "7.2e-2", "0.0070"),
        ]
    end = Fraction("3.8e-3")
    for _, _, _, lo, hi, _ in schedule:
        assert Fraction(lo) == end and Fraction(hi) > Fraction(lo)
        end = Fraction(hi)
    assert end == Fraction("7.2e-2")

    print(f"[Check 5: Regime 4 {len(schedule)} boxes [3.8e-3, 7.2e-2], ALL kappa in [kappa_*-1e-4, kappa_*]]", flush=True)
    res = list(pool.map(_cert_regime4_box, schedule))
    worst = max(r[3] for r in res)
    for name, d0_s, d1_s, c1_new, c1_orig, We in res:
        print(f"  OK {name:>3s} [{d0_s:>6s}, {d1_s:>6s}] | 12 C1_new <= {c1_new:+.5e} (orig={c1_orig:+.5f}, We={We:.3f})", flush=True)
    assert worst < 0
    print(f"[Check 5: Regime 4 {len(schedule)} boxes] PASS in {time.time() - t0:.1f}s (worst 12 C1_new <= {worst:+.5e})", flush=True)


def main():
    t_all = time.time()
    print(f"Starting Part L exact-slope certification (identities, Check 5; CERT_PROCS={CERT_PROCS})...", flush=True)
    check_1_symbolic_identities()
    if not POLY_LEGACY:
        from verify_spinning_integer_plain_global import global_plain_bounds
        d0_hi, half_curvature = global_plain_bounds()
        if d0_hi > Fraction("4.356") or half_curvature < Fraction("55.5"):
            raise ArithmeticError("global plain slope constants changed")
        print("  global plain quadratic bound: PASS (exact rational)", flush=True)
    with ProcessPoolExecutor(max_workers=CERT_PROCS) as pool:
        check_5_regime4_boxes(pool)
    print(f"ALL PART L INPUT CHECKS (1, 5) PASSED in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
