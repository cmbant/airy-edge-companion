"""Shared Arb ball-arithmetic helpers for the integer-spin Part K/L certifiers
(certify_spinning_integer_exact_slope.py and certify_spinning_integer_small_delta.py):
the pure-exponential multiplier coefficient tables M1-M3, interval squares and square roots,
and the edge/slit supremum enclosures. Library only; it has no certificate of its own.
"""
import math

from flint import acb, arb

if not __debug__:  # every check below is an assert; refuse to run with them stripped
    raise SystemExit("FAIL: run without python -O (assertions are the certificate checks)")

DELTA_PHI_STR = "0.15"

# Three explicit pure-exponential slit-holomorphic multipliers:
# M(q; zeta) = exp(a * scale * phi_3(zeta) * sum_{k=1}^K p_k(tau(zeta)) q^k),
# phi_3(zeta) = (zeta / (zeta + 0.15))^3, tau(zeta) = (zeta - 1)/(zeta + 1).
# M1 has scale = 1 (Delta-independent); M2, M3 have scale = Delta.
M1_COEFFS = [["-1.5438", "2.0013", "-2.0057", "1.2321", "-0.366"]]
M2_COEFFS = [
    [
        "-82.1192", "130.8024", "-143.2098", "101.3034", "-45.1333",
        "20.3762", "-26.7411", "34.1837", "-25.7178", "8.9459",
    ],
    [
        "5.3019", "-9.9355", "7.4488", "-1.636", "-3.2014",
        "0", "8.2143", "-13.5158", "7.7976", "-4.9808",
    ],
]
M3_COEFFS = [
    [
        "-168.2171", "302.4417", "-356.5573", "283.3589", "-163.2807",
        "100.7271", "-111.4881", "131.5192", "-108.8642", "55.5233", "-13.5627",
    ],
    [
        "-13.0043", "0", "5.8254", "-10.6349", "0",
        "8.3207", "-1.7863", "-8.2618", "13.8119", "-15.4332", "7.2194",
    ],
]


def arb_sq(x):
    """Tight enclosure of x^2 for an arb ball."""
    lo, hi = x.lower(), x.upper()
    if lo >= 0:
        return (lo * lo).union(hi * hi)
    if hi <= 0:
        return (hi * hi).union(lo * lo)
    m = abs(lo).max(abs(hi))
    return arb(0).union(m * m)


def arb_nonneg_sqrt(x):
    return x.lower().max(arb(0)).sqrt().union(x.upper().max(arb(0)).sqrt())


def cos_on_halfpi(t0, t1):
    c0 = t0.cos().lower().max(arb(0)).union(t0.cos().upper().max(arb(0)))
    c1 = t1.cos().lower().max(arb(0)).union(t1.cos().upper().max(arb(0)))
    if t0.lower() <= 0 <= t1.upper():
        return c0.lower().min(c1.lower()).union(arb(1))
    return c0.union(c1)


def bL_scalar(u, D):
    """Exact (p_L, v_L) = (Re, Im) sqrt((u + i/2)^2 + D) for scalar u >= 0, 0 <= D < 1/4."""
    X = u * u - arb("0.25") + D
    M = (X * X + u * u).sqrt()
    if not X > 0:
        vL = ((M - X) / 2).sqrt()
        pL = u / (2 * vL)
    else:
        pL = ((M + X) / 2).sqrt()
        vL = u / (2 * pL)
    return pL, vL


def bL_box(u_lo, u_hi, D_lo, D_hi):
    """Monotone enclosure of (p_L, v_L) on [u_lo, u_hi] x [D_lo, D_hi]."""
    pL_lo, _ = bL_scalar(u_lo, D_lo)
    pL_hi, _ = bL_scalar(u_hi, D_hi)
    _, vL_lo = bL_scalar(u_lo, D_hi)
    _, vL_hi = bL_scalar(u_hi, D_lo)
    return pL_lo.union(pL_hi), vL_lo.union(vL_hi)


def eval_g_and_deriv_s(A_arb, s_val, delta_arb):
    """Evaluate g_k(-i/s), d/ds g_k(-i/s), and d^2/ds^2 g_k(-i/s) on s = 1/v in [0, 1]."""
    inv_dp = acb(1, 0) / acb(1, delta_arb * s_val)
    phi = inv_dp ** 3
    dphi = acb(0, -3 * delta_arb) * (inv_dp ** 4)
    d2phi = acb(-12 * delta_arb * delta_arb, 0) * (inv_dp ** 5)
    dt = acb(1, s_val)
    tau = acb(1, -s_val) / dt
    dtau = acb(0, -2) / (dt * dt)
    d2tau = acb(-4, 0) / (dt ** 3)
    vals, derivs, d2s = [], [], []
    for row in A_arb:
        p = acb(row[-1])
        dp = acb(0)
        d2p = acb(0)
        for c in reversed(row[:-1]):
            d2p = d2p * tau + 2 * dp
            dp = dp * tau + p
            p = p * tau + c
        vals.append(p * phi)
        derivs.append(dp * dtau * phi + p * dphi)
        d2s.append((d2p * dtau * dtau + dp * d2tau) * phi + 2 * dp * dtau * dphi + p * d2phi)
    return vals, derivs, d2s


def eval_g_mv_s(A_arb, s_lo, s_hi, delta_arb):
    """Second-order Taylor enclosure of g_k(-i/s) on [s_lo, s_hi]."""
    sm = (s_lo + s_hi) / 2
    sb = s_lo.union(s_hi)
    ds = (s_lo - sm).union(s_hi - sm)
    vm, d1m, _ = eval_g_and_deriv_s(A_arb, sm, delta_arb)
    _, _, d2b = eval_g_and_deriv_s(A_arb, sb, delta_arb)
    ds2 = arb_sq(ds)
    return [v + d1 * ds + arb("0.5") * d2 * ds2 for v, d1, d2 in zip(vm, d1m, d2b)]


def eval_g_and_deriv_v(A_arb, v_val, delta_arb):
    """Evaluate g_k(-i*v), d/dv g_k(-i*v), and d^2/dv^2 g_k(-i*v) on slit v in [0, 1]."""
    z = acb(0, -v_val)
    inv_zd = acb(1, 0) / (z + delta_arb)
    phi = (z * inv_zd) ** 3
    dphi = acb(0, -3) * delta_arb * (z * z) * (inv_zd ** 4)
    d2phi = -6 * delta_arb * z * (delta_arb - z) * (inv_zd ** 5)
    inv_z1 = acb(1, 0) / (z + 1)
    tau = (z - 1) * inv_z1
    dtau = acb(0, -2) * (inv_z1 * inv_z1)
    d2tau = 4 * (inv_z1 ** 3)
    vals, derivs, d2s = [], [], []
    for row in A_arb:
        p = acb(row[-1])
        dp = acb(0)
        d2p = acb(0)
        for c in reversed(row[:-1]):
            d2p = d2p * tau + 2 * dp
            dp = dp * tau + p
            p = p * tau + c
        vals.append(p * phi)
        derivs.append(dp * dtau * phi + p * dphi)
        d2s.append((d2p * dtau * dtau + dp * d2tau) * phi + 2 * dp * dtau * dphi + p * d2phi)
    return vals, derivs, d2s


def eval_g_mv_v(A_arb, v_lo, v_hi, delta_arb):
    """Second-order Taylor enclosure of g_k(-i*v) on [v_lo, v_hi]."""
    vm_pt = (v_lo + v_hi) / 2
    vb = v_lo.union(v_hi)
    dv = (v_lo - vm_pt).union(v_hi - vm_pt)
    vm, d1m, _ = eval_g_and_deriv_v(A_arb, vm_pt, delta_arb)
    _, _, d2b = eval_g_and_deriv_v(A_arb, vb, delta_arb)
    dv2 = arb_sq(dv)
    return [v + d1 * dv + arb("0.5") * d2 * dv2 for v, d1, d2 in zip(vm, d1m, d2b)]


# ---------------------------------------------------------------------------
# Check 1: Symbolic identities + 25-digit mpmath Bromwich & pairing cross-check
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Check 2: Rigorous Arb certification of 12 C_1^(new) < 0 on [0, kappa_2/2]
# ---------------------------------------------------------------------------


def arb_12C1_orig_affine_ub(D_lo, D_hi, kappa, n_grid=100):
    """Rigorous Arb affine upper bound 12 C_1^(orig)(b_t(D), D) <= a0 + a1 * (D - D_lo)
    for ALL D in [D_lo, D_hi], using exact concavity of both terms in D and midpoint
    quadrature with certified second-derivative error bounds."""
    pi = arb.pi()
    b1 = arb_nonneg_sqrt((kappa - 2 * D_lo) / 4)
    b2 = arb_nonneg_sqrt((kappa - 2 * D_hi) / 4)
    sh1 = (pi * b1).sinh()
    sh2 = (pi * b2).sinh()
    ch1 = (pi * b1).cosh()
    g0 = (16 / pi) * sh1.log()
    g1 = -4 * ch1 / (sh1 * b1)

    assert (2 * b2 * b2) >= D_lo, (b2, D_lo)
    S_cut = arb(18)
    s_pts = [arb(0)] + [(S_cut * (arb(k) / n_grid) ** 2).mid() for k in range(1, n_grid)] + [S_cut]
    I0_ub = arb(0)
    I1_ub = arb(0)
    sh2_sq = sh2 * sh2
    for k in range(n_grid):
        s0, s1 = s_pts[k], s_pts[k + 1]
        sm = (s0 + s1) / 2
        h = s1 - s0
        xm = (sh2 * sm.cosh()).asinh() / pi
        sqm = (xm * xm + D_lo).sqrt()
        f0m = D_lo / (sqm * (sqm + xm)) if D_lo > 0 else arb(0)
        f1m = xm / (2 * sqm * sqm * sqm)
        xb = ((sh2 * s0.cosh()).asinh() / pi).union((sh2 * s1.cosh()).asinh() / pi)
        chb = s0.cosh().union(s1.cosh())
        shb = s0.sinh().union(s1.sinh())
        den = 1 + sh2_sq * chb * chb
        sqd = den.sqrt()
        xpb = sh2 * shb / (pi * sqd)
        xppb = sh2 * chb * (1 + sh2_sq) / (pi * den * sqd)
        xb2D = xb * xb + D_lo
        sqb = xb2D.sqrt()
        sqb3 = sqb * xb2D
        sqb5 = sqb3 * xb2D
        sqb7 = sqb5 * xb2D
        h3 = (h ** 3) / 24
        if D_lo > 0:
            f0pp_s = (3 * D_lo * xb / sqb5) * (xpb * xpb) + (-D_lo / sqb3) * xppb
            I0_ub += h * f0m + h3 * f0pp_s.upper().max(arb(0))
        f1pp_s = (3 * xb * (2 * xb * xb - 3 * D_lo) / (2 * sqb7)) * (xpb * xpb) + (
            (D_lo - 2 * xb * xb) / (2 * sqb5)
        ) * xppb
        I1_ub += h * f1m + h3 * f1pp_s.upper().max(arb(0))
    x_tail_lo = (S_cut + sh2.log()) / pi
    assert x_tail_lo > 0
    ds_dx_ub = (pi * (1 + (sh2 * S_cut.cosh()) ** 2).sqrt() / (sh2 * S_cut.sinh())).upper()
    I0_tail = ds_dx_ub * ((x_tail_lo * x_tail_lo + D_lo).sqrt() - x_tail_lo) if D_lo > 0 else arb(0)
    I1_tail = ds_dx_ub / (2 * (x_tail_lo * x_tail_lo + D_lo).sqrt())
    a0 = (g0 + (8 / pi) * (I0_ub + I0_tail)).upper()
    a1 = (g1 + (8 / pi) * (I1_ub + I1_tail)).upper()
    return a0, a1


def edge_ub_box(g_list, u_lo, u_hi, D_lo, D_hi, scale_by_Delta):
    """Rigorous Arb upper bound on E_raw(u, D) (if scale_by_Delta=False) or
    E_raw(u, D)/D (if scale_by_Delta=True) over u in [u_lo, u_hi], D in [D_lo, D_hi]."""
    pi = arb.pi()
    u_box = u_lo.union(u_hi)
    pL, vL = bL_box(u_lo, u_hi, D_lo, D_hi)
    u2p = arb_sq(u_box) + arb("0.25")
    vL2 = arb_sq(vL)
    # Exact (1 - 2 v_L)/D = 4 v_L^2 / ((1 + 2 v_L)*(u^2 + v_L^2))
    alpha_per_D = (8 * vL2 * u2p) / ((1 + 2 * vL) * (arb_sq(u_box) + vL2))
    RL2 = arb_sq(pL) + vL2
    th_star = (-pL / vL).atan()
    th_mid = th_star.mid()
    half_pi = pi / 2
    W_ub = sum(abs(g).upper() for g in g_list)

    if scale_by_Delta:
        alpha_lo = alpha_per_D.lower()
        coeff_quad_lo = ((2 * u2p * RL2) / (D_hi * vL)).lower()
        sd = D_hi.sqrt()
    else:
        alpha_lo = (alpha_per_D * D_lo).lower()
        coeff_quad_lo = ((2 * u2p * RL2) / vL).lower()
        sd = D_hi.sqrt()

    assert alpha_lo > 0 and coeff_quad_lo > 0
    RT_max = ((W_ub + (10 if scale_by_Delta else arb("1"))) / alpha_lo).upper()

    u_mid = float(u_box.mid())
    r_st = 2.0 * math.asinh(math.cosh(math.pi * u_mid)) / (u_mid * u_mid + 0.25)
    fracs = [
        0.0, 0.01, 0.03, 0.06, 0.11, 0.18, 0.27, 0.38, 0.50, 0.65,
        0.80, 0.92, 1.00, 1.08, 1.20, 1.40, 1.7, 2.2, 3.0, 4.5, 7.0,
    ]
    rt_pts = [arb(0)]
    for f in fracs[1:]:
        val = arb(str(round(f * r_st, 6)))
        if val < RT_max:
            rt_pts.append(val)
    rt_pts.append(RT_max)
    assert rt_pts[0] == 0 and rt_pts[-1].contains(RT_max) and all(rt_pts[i] < rt_pts[i + 1] for i in range(len(rt_pts) - 1))

    offsets = [arb(0)] + [sd * arb(str(m)) for m in [0.05, 0.15, 0.35, 0.8, 1.8, 4.0, 9.0]]
    for fixed in [0.35, 0.9, 2.0]:
        if arb(str(fixed)) > offsets[-1]:
            offsets.append(arb(str(fixed)))
    th_pts = sorted(
        [-half_pi, arb(0), half_pi]
        + [(th_mid - o).max(-half_pi) for o in offsets]
        + [(th_mid + o).min(half_pi) for o in offsets]
    )
    # Use exact dyadic cuts and retain both outward endpoints of the angle range.
    th_clean = [(-half_pi).lower()]
    for pt in th_pts:
        cut = pt.mid()
        if cut - th_clean[-1] > arb("1e-9") and half_pi.upper() - cut > arb("1e-9"):
            th_clean.append(cut)
    th_clean.append(half_pi.upper())
    assert th_clean[0] <= -half_pi and th_clean[-1] >= half_pi and all(
        th_clean[i] < th_clean[i + 1] for i in range(len(th_clean) - 1)
    )

    def th_geom(t0, t1):
        tb = t0.union(t1)
        sin2_lo = arb_sq((tb - th_star).sin()).lower()
        ct = cos_on_halfpi(t0, t1)
        st = tb.sin()
        ct2 = arb_sq(ct)
        q_rate_re = -(u2p * ct2) / vL
        q_rate_im = (u2p * ct * st) / vL
        quad_ub = -(alpha_lo + coeff_quad_lo * sin2_lo)
        return quad_ub, q_rate_re, q_rate_im

    th_data = [(t0, t1, *th_geom(t0, t1)) for t0, t1 in zip(th_clean[:-1], th_clean[1:])]
    # Visit bins nearest (r_st, th_mid) first so best_ub initializes tightly and prunes >95% of boxes!
    th_data.sort(key=lambda item: abs(float((item[0] + item[1]) / 2 - th_mid)))
    r_pairs = list(zip(rt_pts[:-1], rt_pts[1:]))
    r_pairs.sort(key=lambda pair: abs(0.5 * (float(pair[0]) + float(pair[1])) - r_st))

    K = len(g_list)
    assert K in (1, 2), f"edge_ub_box expects K in (1, 2), got {K}"
    # Initialize best_ub to the rigorous tail floor on r_tilde > RT_max (-10 if scale_by_Delta else -1).
    best_ub = arb("-10") if scale_by_Delta else arb("-1")
    r_tol = arb("0.03") if scale_by_Delta else arb("0.06")
    for r0, r1 in r_pairs:
        for t0, t1, quad_ub, qre, qim in th_data:
            if (quad_ub * r0 + W_ub) <= best_ub:
                continue
            stk = [(r0, r1, t0, t1, quad_ub, qre, qim, 0)]
            while stk:
                a0, a1, ta, tb_hi, qub, qr, qi, dep = stk.pop()
                qt = qub * a0
                if qt + W_ub <= best_ub:
                    continue
                ab = a0.union(a1)
                re_e = (qr.lower() * a1).union(qr.upper().min(arb(0)) * a0)
                im_e = qi * ab
                qq = acb(re_e, im_e).exp()
                qs = (g_list[0] * qq).real
                if K == 2:
                    qs = qs + (g_list[1] * (qq * qq)).real
                uu = (qt + qs).upper()
                if uu <= best_ub:
                    continue
                q_mag = abs(qq).upper()
                r_q_err = W_ub * q_mag * (abs(qr).upper() + abs(qi).upper()) * (a1 - a0)
                th_q_err = W_ub * q_mag * (u2p.upper() / vL.lower()) * (tb_hi - ta) * a1
                if dep < 10 and ((a1 - a0) > r_tol or r_q_err > arb("0.04") or th_q_err > arb("0.04")):
                    if th_q_err > r_q_err and (tb_hi - ta) > arb("1e-5"):
                        tm = (ta + tb_hi) / 2
                        stk.append((a0, a1, ta, tm, *th_geom(ta, tm), dep + 1))
                        stk.append((a0, a1, tm, tb_hi, *th_geom(tm, tb_hi), dep + 1))
                    else:
                        am = (a0 + a1) / 2
                        stk.append((a0, am, ta, tb_hi, qub, qr, qi, dep + 1))
                        stk.append((am, a1, ta, tb_hi, qub, qr, qi, dep + 1))
                else:
                    best_ub = best_ub.max(uu)
    assert best_ub.is_finite() and best_ub > arb("-1e8")
    return best_ub


def max_trig_poly_ub(lam_list, rho, n_ang=32):
    """Rigorous Arb upper bound on max_{theta in [0, 2pi]} Re sum_{k=1}^K lam_k rho^k e^{i k theta}."""
    assert len(lam_list) in (1, 2), f"max_trig_poly_ub expects K in (1, 2), got {len(lam_list)}"
    if len(lam_list) == 1:
        val = (abs(lam_list[0]) * rho).upper()
        assert val.is_finite()
        return val
    two_pi = 2 * arb.pi()
    c1 = lam_list[0] * rho
    c2 = lam_list[1] * (rho * rho)
    best = arb("-1e9")
    for j in range(n_ang):
        a0 = two_pi * j / n_ang
        a1 = two_pi * (j + 1) / n_ang
        ab = a0.union(a1)
        e1 = acb(0, ab).exp()
        e2 = acb(0, 2 * ab).exp()
        ub = (c1 * e1 + c2 * e2).real.upper()
        best = best.max(ub)
    assert best.is_finite()
    return best


def slit_ub_box(lam_list, x_lo, x_hi, D_lo, D_hi):
    """Rigorous Arb upper bound on S_slit(x, D) = sup_{u>=0}[psi_slit(u) - f_x(u)]
    for x in [x_lo, x_hi], D in [D_lo, D_hi], using a finite list of Cauchy radii."""
    pi = arb.pi()
    # f_x(u) = 4*pi*(sqrt(x^2 + D + u/2) - sqrt(x^2 + D)) decreases in (x^2 + D),
    # so f_x(u) >= f_{s_hi}(u) where s_hi = x_hi^2 + D_hi!
    s_hi = x_hi * x_hi + D_hi
    sq_s = s_hi.sqrt()
    th0 = (pi / sq_s).mid()
    th_cands = [
        th0, th0 * arb("0.9"), th0 * arb("0.7"), th0 * arb("0.4"),
        arb("1.0"), arb("0.0"), arb("-0.12"), arb("-0.30"), -arb(2).log(),
    ]
    M_vals = [max_trig_poly_ub(lam_list, (-th).exp(), n_ang=72) for th in th_cands]

    # Analytic tail: for u >= U_big, last candidate (-log 2) gives -u log 2 + M_last <= 0
    M_last = M_vals[-1]
    U_big = (M_last / arb(2).log()).upper().max(arb("0.01"))

    # Adaptive 1D subdivision on u in [0, U_big]
    # Note: on [u0, u1], u*th - f(u) <= max(u0*th, u1*th) - f(u0) (since f is increasing!)
    # Better: f'(u) = pi / sqrt(s_hi + u/2), and for each candidate th, u*th - f(u) is
    # CONVEX in u (since -f(u) is convex!), so its maximum on [u0, u1] is ATTAINED AT AN ENDPOINT u0 or u1!
    def f_lo(u):
        return 4 * pi * ((s_hi + u / 2).sqrt() - sq_s)

    u_pts = [arb(0)]
    p_cur = arb("1e-7")
    while p_cur < U_big:
        u_pts.append(p_cur)
        p_cur = (p_cur * arb("2.2")).mid()
    u_pts.append(U_big)
    assert u_pts[0] == 0 and u_pts[-1].contains(U_big) and all(u_pts[i] < u_pts[i + 1] for i in range(len(u_pts) - 1))

    best_S = arb(0)
    for i in range(len(u_pts) - 1):
        u0, u1 = u_pts[i], u_pts[i + 1]
        # Convexity of (u*th + M - f(u)) in u: for EVERY th_cands[ell],
        # max_{u in [u0, u1]} (u*th + M - f(u)) <= max(val(u0), val(u1))!
        # Wait: min_ell max(v_ell(u0), v_ell(u1)) is STILL a valid upper bound on
        # max_{u in [u0, u1]} min_ell v_ell(u) (by minimax inequality max min <= min max)!
        f0, f1 = f_lo(u0), f_lo(u1)
        box_ub = arb("1e9")
        for th, Mv in zip(th_cands, M_vals):
            v0 = (u0 * th + Mv - f0).upper()
            v1 = (u1 * th + Mv - f1).upper()
            cand = v0.max(v1)
            if cand < box_ub:
                box_ub = cand
        best_S = best_S.max(box_ub)
    assert best_S.is_finite()
    return best_S
