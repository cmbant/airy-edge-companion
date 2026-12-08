"""Rigorous Arb ball-arithmetic certificate for Prop. AL.26 (Line 10 non-HB gap)
and floating-point consistency checks for the data of Paper I's all-even-level deep-gap family (m=4,6,8,10).

Part A (certified in outward-rounded Arb ball arithmetic, fail-closed):
  For y = 5/2, lam = 10, let h = h_{10, 5/2} be the weighted Fredholm function of
  a research note and S = {u_1, u_2, u_3} its top three zeros.
  1. Encloses u_1 > u_2 > u_3 > u_4 and certifies h has no other zeros on [u_4, +inf).
     Weighted quadrature (Thm AQ.2 + Lem Q.7) then gives u_sh(S) <= u_4.
  2. Encloses b in (u_4, u_3) and r_hi > u_1 solving L_H(5/2) = L'_H(5/2) = 0 for
     H(u) = (u - b)(u - r_hi) h(u)^2 / ((u - u_1)(u - u_2)(u - u_3)) in G (hence int H = 0).
  3. Certifies L''_H > 0 on [2.30, 2.70] and L_H(z) > 0 on all of (0, +inf) \\ {5/2},
     proving u_LP(S) >= b > u_4 >= u_sh(S).
  4. Certifies the positive-mass shell buffer B_0 for S at every v < u_3 via exact
     two-term Dirichlet quadrature: int B_0 > 0.

Part B (floating-point consistency checks in Arb/mpmath, not certificates):
  For the all-even-level deep-gap HB family N_eta = P_eta Ai + Q Ai' at m = 4, 6, 8, 10
  (eta = 1e-3) it checks ONLY: positive partial-fraction residues (strict HB), D(t_n) > 0
  on t_m..t_{m+m/2}, and the placement t_{m+m/2} < tau_N < t_{m+m/2-1} of the node-square
  mean tau_N. It does NOT check u_LP < t_{m+k-1}; that statement is proved analytically in
  Paper I (Remark rem:airy-even-deep-gap, supplement), and is not tested here.
  Part A's coverage of z >= 15 is a monotone dominance argument evaluated at z = 15.
"""
from __future__ import annotations

import sys
import time
from math import factorial
from flint import acb, arb, arb_mat, ctx

ctx.prec = 96
Y = arb("2.5")
LAM = arb(10)
RANK = 36
SPLIT = 12
END = 28

CHECKS_PASSED = 0
CHECKS_FAILED = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS_PASSED, CHECKS_FAILED
    if cond:
        CHECKS_PASSED += 1
        print(f"  [PASS] {msg}")
    else:
        CHECKS_FAILED += 1
        print(f"  [FAIL] {msg}")


def gaussian_prefactor(y: arb) -> arb:
    return (y**3 / 12).exp() / (4 * arb.pi() * y).sqrt()


def integrate_arb(fn, a, b, tol="1e-14") -> arb:
    val = acb.integral(lambda t, analytic: fn(t), a, b, abs_tol=arb(tol), rel_tol=arb(tol))
    if not val.is_finite():
        raise ValueError(f"non-finite integral on [{a}, {b}]")
    return val.real


def operator_tail_norm(y: arb) -> arb:
    ratio = arb(SPLIT) ** 2 / (2 * y * (RANK + 1))
    check(bool(ratio < 1), f"Fredholm tail geometric ratio < 1 ({float(ratio.upper()):.4f})")
    peak = ((y**4 + 8 * RANK * y).sqrt() - y**2) / 2
    first = (
        (2 * arb.pi() * y).sqrt() * peak ** (2 * RANK)
        * (-y * peak - peak**2 / (2 * y)).exp()
        / ((2 * y) ** RANK * factorial(RANK))
    )
    return gaussian_prefactor(y) * (first / (1 - ratio) + (-y * SPLIT).exp() / y)


class CertifiedH:
    def __init__(self):
        self.norm = [((2 * Y) ** n * factorial(n)).sqrt() for n in range(RANK)]
        self.gram_tail = (-Y * END).exp() / Y
        self.vec_tail = self.gram_tail.sqrt()
        moments = [
            integrate_arb(lambda t: t**n * (-Y * t - t**2 / (2 * Y)).exp(), 0, END, tol="1e-18")
            for n in range(2 * RANK - 1)
        ]
        G = arb_mat([
            [moments[j + k] / (self.norm[j] * self.norm[k]) + arb(0, self.gram_tail) for k in range(RANK)]
            for j in range(RANK)
        ])
        self.pref = gaussian_prefactor(Y)
        M = arb_mat(RANK, RANK)
        for j in range(RANK):
            for k in range(RANK):
                M[j, k] = LAM * self.pref * G[j, k] + (arb(1) if j == k else arb(0))
        rhs = arb_mat(RANK, 1)
        rhs[0, 0] = self.pref
        self.c = M.solve(rhs)
        self.c_scaled = [self.c[n, 0] / self.norm[n] for n in range(RANK)]
        self.sum_abs_c = sum(abs(self.c[n, 0]) for n in range(RANK))
        self.tail_norm = operator_tail_norm(Y)
        self.err_q = LAM * self.tail_norm * (self.pref / Y.sqrt())
        self.total_h_err_fac = LAM * self.err_q + LAM * self.vec_tail * self.sum_abs_c
        qN_L2 = integrate_arb(lambda t: self.qN_acb(t) ** 2, 0, END, tol="1e-12").sqrt()
        self.q_L2_upper = qN_L2 + self.vec_tail * self.sum_abs_c + self.err_q
        self.Cq = self.pref * (1 + LAM * self.q_L2_upper / Y.sqrt())
        self.q_L1_upper = 2 * self.Cq / Y

    def qN_acb(self, t):
        val = acb(0)
        for n in range(RANK - 1, -1, -1):
            val = val * t + self.c_scaled[n]
        return val * (-Y * t / 2 - t**2 / (4 * Y)).exp()

    def hN_acb(self, u, tol="1e-12"):
        inner = acb.integral(
            lambda t, analytic: self.qN_acb(t) * (t + u).airy_ai(),
            0, END, abs_tol=arb(tol), rel_tol=arb(tol),
        )
        return u.airy_ai() - LAM * inner

    def _sqrtK_upper(self, u: arb) -> arb:
        a = arb(u.lower())
        ai_a, aip_a = a.airy_ai(), a.airy_ai(derivative=1)
        return abs(aip_a).upper() if bool(a > 0) else (aip_a**2 - a * ai_a**2).sqrt().upper()

    def _sqrtK1_upper(self, u: arb) -> arb:
        a = arb(u.lower())
        ai_a, aip_a = a.airy_ai(), a.airy_ai(derivative=1)
        if bool(a > 0):
            return ((-2 * ai_a * aip_a + a**2 * ai_a**2) / 3).sqrt().upper()
        return (-(2 * ai_a * aip_a + a * aip_a**2 - a**2 * ai_a**2) / 3).sqrt().upper()

    def eval_ball(self, u) -> arb:
        u = arb(u)
        return self.hN_acb(acb(u)).real + arb(0, self.total_h_err_fac * self._sqrtK_upper(u))

    def eval_deriv_ball(self, u) -> arb:
        u = arb(u)
        inner = integrate_arb(lambda t: self.qN_acb(t) * (t + u).airy_ai(derivative=1), 0, END, tol="1e-11")
        return u.airy_ai(derivative=1) - LAM * inner + arb(0, self.total_h_err_fac * self._sqrtK1_upper(u))


def bisect_root(fn, lo, hi, tol=arb("1e-11")) -> arb:
    lo, hi = arb(lo), arb(hi)
    flo, fhi = fn(lo), fn(hi)
    check(bool(flo * fhi < 0), f"Root bracket [{float(lo):.4f}, {float(hi):.4f}] sign change")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        fmid = fn(mid)
        if bool(flo * fmid < 0):
            hi, fhi = mid, fmid
        elif bool(fmid * fhi < 0):
            lo, flo = mid, fmid
        else:
            break
    return (lo + hi) / 2 + arb(0, (hi - lo) / 2)


def certify_sign_adaptive(fn, a, b, want_sgn, min_w=arb("1e-6")) -> tuple[bool, int]:
    stack = [(arb(a), arb(b))]
    evals = 0
    while stack:
        x0, x1 = stack.pop()
        m, r = (x0 + x1) / 2, (x1 - x0) / 2
        val = fn(m + arb(0, r))
        evals += 1
        if bool(val * want_sgn > 0):
            continue
        if bool(x1 - x0 < min_w):
            return False, evals
        stack.append((m, x1))
        stack.append((x0, m))
    return True, evals


def f0_eval_and_deriv(u, hu, hpu, us):
    d0, d1, d2 = u - us[0], u - us[1], u - us[2]
    denom = d0 * d1 * d2
    return hu**2 / denom, (2 * hu * hpu - hu**2 * (1 / d0 + 1 / d1 + 1 / d2)) / denom


def g_enclose(t_ball: arb) -> arb:
    def g_pt(x: arb) -> arb:
        if bool(abs(x) < arb("1e-12")):
            return 1 + x / 2 + x**2 / 6 + arb(0, abs(x) ** 3)
        return (x.exp() - 1) / x
    lo, hi = g_pt(arb(t_ball.lower())), g_pt(arb(t_ball.upper()))
    return (lo + hi) / 2 + arb(0, (hi - lo) / 2)


def certify_line10() -> None:
    print("=== Part A: Arb ball-arithmetic certificate for Prop. AL.26 (Line 10, y=5/2, lam=10) ===")
    t0 = time.time()
    H = CertifiedH()
    print(f"  Fredholm init ({time.time()-t0:.2f}s): ||q||_2 <= {float(H.q_L2_upper.upper()):.6f}, E_h <= {float(H.total_h_err_fac.upper()):.3e}")

    # 1. Enclose u_1..u_4 and certify global zero-freeness on [u_4, +inf) \ {u_1..u_4}
    brackets = [(-0.876, -0.874), (-3.570, -3.568), (-5.156, -5.153), (-6.495, -6.492)]
    us = [bisect_root(H.eval_ball, a, b) for a, b in brackets]
    for j, uj in enumerate(us, 1):
        print(f"  u_{j} = {uj}")
    check(bool(us[3] < us[2] < us[1] < us[0]), "Strict ordering u_4 < u_3 < u_2 < u_1")

    u_top = arb(1)
    ratio_top = LAM * H.q_L2_upper / (2 * u_top.sqrt()).sqrt()
    check(bool(ratio_top < 1), f"h(u) > 0 for all u >= 1 (tail ratio <= {float(ratio_top.upper()):.6f} < 1)")

    eps_z = arb("1e-3")
    for j, uj in enumerate(us, 1):
        dp = H.eval_deriv_ball(arb(uj.mid()) + arb(0, eps_z))
        check(bool(dp > 0 or dp < 0), f"h' nonzero on [u_{j} +/- 1e-3]: {dp}")

    for a_g, b_g, sgn in [
        (us[3].mid() + eps_z, us[2].mid() - eps_z, -1),
        (us[2].mid() + eps_z, us[1].mid() - eps_z, +1),
        (us[1].mid() + eps_z, us[0].mid() - eps_z, -1),
        (us[0].mid() + eps_z, u_top, +1),
    ]:
        ok, n_ev = certify_sign_adaptive(H.eval_ball, a_g, b_g, sgn)
        check(ok, f"Zero-free gap [{float(a_g):.3f}, {float(b_g):.3f}] sgn {sgn:+d} ({n_ev} evals)")

    # 2. Analytic left-tail constant on x >= 20 via W(x) Gronwall bound
    x0 = arb(10)
    ai_m10, aip_m10 = (-x0).airy_ai(), (-x0).airy_ai(derivative=1)
    W_x0 = x0.sqrt() * ai_m10**2 + aip_m10**2 / x0.sqrt() - ai_m10 * aip_m10 / (2 * x0 ** arb("1.5"))
    V_max = W_x0 / (1 - 1 / (4 * x0 ** arb("1.5"))) * (1 / (3 * x0 ** arb("1.5"))).exp()
    sqrtV = V_max.sqrt()
    ai_sup = max(arb(0).airy_ai().upper(), (sqrtV / x0 ** arb("0.25")).upper())
    for i in range(100):
        bl, br = -x0 + x0 * i / 100, -x0 + x0 * (i + 1) / 100
        v = abs(((bl + br) / 2 + arb(0, (br - bl) / 2)).airy_ai()).upper()
        if bool(v > ai_sup):
            ai_sup = v
    X_LEFT, U_RIGHT = arb(20), arb(11)
    C_h_left = (1 + arb(2) ** arb("0.25") * LAM * H.q_L1_upper) * sqrtV + (
        LAM * ai_sup * H.q_L1_upper * (-Y * X_LEFT / 4).exp() * X_LEFT ** arb("0.25")
    )
    C_F0_left = C_h_left**2 / (1 + us[2] / X_LEFT) ** 3

    # 3. High-precision moments m_0..m_4 at z = 5/2 via acb.integral on h_N
    delta_p = arb("1e-5")
    u3m, u2m, u1m = us[2].mid(), us[1].mid(), us[0].mid()
    panels = [
        (-X_LEFT, arb(-10)), (arb(-10), u3m - arb("0.1")), (u3m - arb("0.1"), u3m - delta_p),
        (u3m + delta_p, u3m + arb("0.1")), (u3m + arb("0.1"), u2m - arb("0.1")), (u2m - arb("0.1"), u2m - delta_p),
        (u2m + delta_p, u2m + arb("0.1")), (u2m + arb("0.1"), u1m - arb("0.1")), (u1m - arb("0.1"), u1m - delta_p),
        (u1m + delta_p, u1m + arb("0.1")), (u1m + arb("0.1"), arb(1)), (arb(1), arb(4)),
        (arb(4), arb(7)), (arb(7), U_RIGHT),
    ]
    pole_hp = []
    for j in range(3):
        bj = us[j].mid() + arb(0, delta_p)
        Mp = abs(H.eval_deriv_ball(bj)).upper()
        od = arb(1)
        for i in range(3):
            if i != j:
                od *= abs(bj - us[i]).lower()
        pole_hp.append((bj, 2 * delta_p, (delta_p + us[j].rad()) * Mp**2 / od))

    def h_pert_bound(k: int, z_up: arb) -> arb:
        tot = arb(0)
        for a, b in panels:
            sk = H._sqrtK_upper(a)
            hm = (2 * a.airy_ai()).upper() if bool(a >= 1) else (ai_sup + LAM * H.q_L2_upper * sk).upper()
            dh2 = (2 * hm + H.total_h_err_fac * sk) * H.total_h_err_fac * sk
            dists = [min(abs(a - us[j]).lower(), abs(b - us[j]).lower()) for j in range(3)]
            idx = min(range(3), key=lambda j: float(dists[j]))
            d_max = max(abs(a - us[idx]).upper(), abs(b - us[idx]).upper())
            other = arb(1)
            for j in range(3):
                if j != idx:
                    other *= dists[j]
            tot += dh2 * max(abs(a), abs(b)) ** k * (z_up * b).exp() * (d_max / dists[idx]).log() / other
        return tot.upper()

    m = []
    for k in range(5):
        s_k = arb(0)
        for a, b in panels:
            val = acb.integral(
                lambda u, analytic, kk=k: (
                    u**kk * H.hN_acb(u, tol="1e-12") ** 2 / ((u - us[0]) * (u - us[1]) * (u - us[2])) * (Y * u).exp()
                ),
                a, b, abs_tol=arb("1e-10"), rel_tol=arb("1e-10"),
            )
            s_k += val.real
        s_k += arb(0, h_pert_bound(k, Y))
        for bj, wj, fb in pole_hp:
            s_k += arb(0, (wj * fb * abs(bj) ** k * (Y * bj).exp()).upper())
        lt = (C_F0_left * X_LEFT ** (k - arb("3.5")) * (-Y * X_LEFT).exp() / Y if k <= 3
              else C_F0_left * X_LEFT.sqrt() * (-Y * X_LEFT).exp() * (1 / Y + 1 / (2 * X_LEFT * Y**2)))
        s_k += arb(0, lt.upper())
        rate = 2 * U_RIGHT.sqrt() - Y
        pref_rt = 4 * U_RIGHT.airy_ai() ** 2 / (U_RIGHT - us[0]) ** 3 * (Y * U_RIGHT).exp()
        rt_poly = sum((factorial(k) // (factorial(j) * factorial(k - j))) * U_RIGHT ** (k - j) * factorial(j) / rate ** (j + 1) for j in range(k + 1))
        s_k += arb(0, (pref_rt * rt_poly).upper())
        m.append(s_k)

    det = -m[1] ** 2 + m[0] * m[2]
    check(bool(det > 0) or bool(det < 0), f"det(m0 m2 - m1^2) != 0, enclosure excludes 0 ({det})")
    s_val = (-m[2] * m[1] + m[0] * m[3]) / det
    p_val = (m[1] * m[3] - m[2] ** 2) / det
    disc = (s_val**2 - 4 * p_val).sqrt()
    b_val, r_val = (s_val - disc) / 2, (s_val + disc) / 2
    L2_Y = m[4] - s_val * m[3] + p_val * m[2]
    print(f"  b = {b_val}, r_hi = {r_val}, L''_H(5/2) = {L2_Y}")
    check(bool(us[3] < b_val and b_val < us[2]), f"u_4 < b < u_3 (gap b - u_4 >= {float((b_val - us[3]).lower()):.5f})")
    check(bool(r_val > us[0]), f"r_hi > u_1 (r_hi in [{float(r_val.lower()):.4f}, {float(r_val.upper()):.4f}])")
    check(bool(L2_Y > 0), f"L''_H(5/2) >= {float(L2_Y.lower()):.6f} > 0")

    # 4. Cached real-line table on [-36, 11] for global positivity of L_H(z)
    X_SMALL, delta_c = arb(36), arb("2e-4")
    excl_c = sorted([(us[j].mid() - delta_c, us[j].mid() + delta_c) for j in range(3)], key=lambda p: float(p[0]))
    segs_c, cur = [], -X_SMALL
    for lo, hi in excl_c:
        segs_c.append((cur, lo))
        cur = hi
    segs_c.append((cur, U_RIGHT))
    grid_c = []
    for a, b in segs_c:
        pos = a
        while bool(pos < b):
            pf = float(pos)
            dp = min(abs(pf - float(us[j].mid())) for j in range(3))
            step = arb("0.005") if dp < 0.03 else (arb("0.03") if -8.0 <= pf <= 4.0 else (arb("0.07") if pf < -8.0 else arb("0.1")))
            nxt = min(pos + step, b, key=float)
            grid_c.append((pos, nxt))
            pos = nxt

    cache = []
    for a, b in grid_c:
        mm, rr = (a + b) / 2, (b - a) / 2
        bm = mm + arb(0, rr)
        hm, hpm, hpb = H.eval_ball(mm), H.eval_deriv_ball(mm), H.eval_deriv_ball(bm)
        hb = hm + hpb * arb(0, rr)
        F0m, F0pm = f0_eval_and_deriv(mm, hm, hpm, us)
        F0b, F0pb = f0_eval_and_deriv(bm, hb, hpb, us)
        qm, qb = mm**2 - s_val * mm + p_val, bm**2 - s_val * bm + p_val
        qpm, qpb = 2 * mm - s_val, 2 * bm - s_val
        cache.append((mm, rr, bm, qm * F0m, qpm * F0m + qm * F0pm, qb * F0b, qpb * F0b + qb * F0pb))

    pole_c = []
    for j in range(3):
        bj = us[j].mid() + arb(0, delta_c)
        Mp = abs(H.eval_deriv_ball(bj)).upper()
        od = arb(1)
        for i in range(3):
            if i != j:
                od *= abs(bj - us[i]).lower()
        pole_c.append((bj, 2 * delta_c, (delta_c + us[j].rad()) * Mp**2 / od * abs(bj**2 - s_val * bj + p_val).upper()))

    C_H_left = C_F0_left * (1 + abs(b_val) / X_LEFT) * (1 + abs(r_val) / X_LEFT)

    # 5. L''_H > 0 on [2.30, 2.70]
    dz = arb("0.20")
    L2_min = arb(100)
    for i in range(8):
        za, zb = (Y - dz) + (2 * dz) * i / 8, (Y - dz) + (2 * dz) * (i + 1) / 8
        z = (za + zb) / 2 + arb(0, (zb - za) / 2)
        tot = arb(0)
        for mm, rr, bm, Hm, Hpm, Hb, Hpb in cache:
            if bool(mm + rr <= -X_LEFT):
                continue
            ezm, ezb = (z * mm).exp(), (z * bm).exp()
            fpm = (2 * mm * Hm + mm**2 * Hpm + z * mm**2 * Hm) * ezm
            fpb = (2 * bm * Hb + bm**2 * Hpb + z * bm**2 * Hb) * ezb
            tot += 2 * rr * (mm**2 * Hm * ezm) + arb(0, rr**2 * abs(fpb - fpm).upper())
        for bj, wj, hb in pole_c:
            tot += arb(0, (wj * hb * abs(bj) ** 2 * (z * bj).exp()).upper())
        z_lo = arb(z.lower())
        tot += arb(0, (C_H_left * X_LEFT.sqrt() * (-z_lo * X_LEFT).exp() * (1 / z_lo + 1 / (2 * X_LEFT * z_lo**2))).upper())
        if bool(tot.lower() < L2_min):
            L2_min = arb(tot.lower())
    check(bool(L2_min > 0), f"L''_H([2.30, 2.70]) >= {float(L2_min):.6f} > 0")

    # 6. Small z in (0, 0.04]: L_H(z)/z >= int_{-36}^{11} H(u) u g(zu) du > 0
    z0 = arb("0.04")
    small_min = arb(100)
    for z_sub in [arb("0.01") + arb(0, arb("0.01")), arb("0.03") + arb(0, arb("0.01"))]:
        tot = arb(0)
        for mm, rr, bm, Hm, Hpm, Hb, Hpb in cache:
            gm, gb = g_enclose(z_sub * mm), g_enclose(z_sub * bm)
            fpm = Hpm * mm * gm + Hm * (z_sub * mm).exp()
            fpb = Hpb * bm * gb + Hb * (z_sub * bm).exp()
            tot += 2 * rr * (Hm * mm * gm) + arb(0, rr**2 * abs(fpb - fpm).upper())
        for bj, wj, hb in pole_c:
            tot += arb(0, (wj * hb * abs(bj) * g_enclose(z_sub * bj)).upper())
        if bool(tot.lower() < small_min):
            small_min = arb(tot.lower())
    check(bool(small_min > 0), f"Small z in (0, 0.04]: L_H(z)/z >= {float(small_min):.5f} > 0")

    # 7. Large z >= 15.0
    u_split, r_lo, r_up, Z1 = arb("0.5"), arb(r_val.lower()), arb(r_val.upper()), arb(15)
    right_mass, mid_abs, far_abs = arb(0), arb(0), arb(0)
    for mm, rr, bm, Hm, Hpm, Hb, Hpb in cache:
        if bool(mm + rr <= -X_LEFT):
            continue
        if bool(bm.lower() >= r_up + arb("0.4")):
            right_mass += 2 * rr * Hm + arb(0, rr**2 * abs(Hpb - Hpm).upper())
        elif bool(bm.lower() >= r_up) and bool(Hb >= 0):
            continue
        elif bool(bm.upper() <= u_split):
            far_abs += 2 * rr * abs(Hb).upper()
        else:
            mid_abs += 2 * rr * abs(Hb).upper()
    for _, wj, hb in pole_c:
        far_abs += wj * hb
    far_abs += (2 * C_H_left / X_LEFT.sqrt()).upper()
    large_margin = right_mass * (arb("0.4") * Z1).exp() - mid_abs - (-Z1 * (r_lo - u_split)).exp() * far_abs
    check(bool(large_margin > 0), f"Large z >= 15.0: margin >= {float(large_margin.lower()):.6f} > 0")

    # 8. Compact middle [0.04, 2.30] U [2.70, 15.0]
    def eval_LH_em1(zb: arb) -> arb:
        tot = arb(0)
        for mm, rr, bm, Hm, Hpm, Hb, Hpb in cache:
            ezm, ezb = (zb * mm).exp(), (zb * bm).exp()
            fpm = Hpm * (ezm - 1) + zb * Hm * ezm
            fpb = Hpb * (ezb - 1) + zb * Hb * ezb
            tot += 2 * rr * (Hm * (ezm - 1)) + arb(0, rr**2 * abs(fpb - fpm).upper())
        for bj, wj, hb in pole_c:
            tot += arb(0, (wj * hb * abs((zb * bj).exp() - 1)).upper())
        return tot

    def eval_LH_direct(zb: arb, x_cut: arb) -> arb:
        tot = arb(0)
        for mm, rr, bm, Hm, Hpm, Hb, Hpb in cache:
            if bool(mm + rr <= -x_cut):
                continue
            ezm, ezb = (zb * mm).exp(), (zb * bm).exp()
            tot += 2 * rr * (Hm * ezm) + arb(0, rr**2 * abs((Hpb + zb * Hb) * ezb - (Hpm + zb * Hm) * ezm).upper())
        for bj, wj, hb in pole_c:
            tot += arb(0, (wj * hb * (zb * bj).exp()).upper())
        z_lo = arb(zb.lower())
        tot += arb(0, (C_H_left * x_cut ** arb("-1.5") * (-z_lo * x_cut).exp() / z_lo).upper())
        return tot

    for label, a_s, b_s, fn in [
        ("[0.04, 0.45] (zero-tail)", z0, arb("0.45"), eval_LH_em1),
        ("[0.45, 0.80] (X=36)", arb("0.45"), arb("0.80"), lambda z: eval_LH_direct(z, X_SMALL)),
        ("[0.80, 2.30] (X=20)", arb("0.80"), Y - dz, lambda z: eval_LH_direct(z, X_LEFT)),
        ("[2.70, 15.0] (X=20)", Y + dz, Z1, lambda z: eval_LH_direct(z, X_LEFT)),
    ]:
        ok, nev = certify_sign_adaptive(fn, a_s, b_s, +1, min_w=arb("1e-3"))
        check(ok, f"L_H(z) > 0 on {label} ({nev} evals)")

    # 9. Positive-mass shell buffer B_0 via exact 2-term Dirichlet quadrature
    a1 = bisect_root(lambda x: x.airy_ai(), "-2.34", "-2.33", tol=arb("1e-20"))
    a2 = bisect_root(lambda x: x.airy_ai(), "-4.09", "-4.08", tol=arb("1e-20"))
    a3 = bisect_root(lambda x: x.airy_ai(), "-5.53", "-5.52", tol=arb("1e-20"))
    b0_t = lambda ak, o2, o1: (ak - us[2]) * (ak - us[1]) * (ak - us[0]) * (ak - 20) / ((ak - o2) ** 2 * (ak - o1))
    int_B0 = b0_t(a1, a3, a2) + b0_t(a3, a1, a2)
    check(bool(a3 < us[2] < a2 < us[1] < a1 < us[0]), "Interlacing a_3 < u_3 < a_2 < u_2 < a_1 < u_1")
    check(bool(int_B0 > 0), f"Buffer B_0 exact Dirichlet integral = {int_B0} > 0")
    print(f"  Part A elapsed: {time.time() - t0:.2f}s")


def check_prop_al23_family() -> None:
    print("=== Part B: floating-point consistency checks for the all-even-level deep-gap HB data ===")
    import numpy as np
    from scipy.special import ai_zeros, airy
    from scipy.optimize import brentq

    _, apz, _, _ = ai_zeros(40)
    eta = 1e-3
    for k in (2, 3, 4, 5):
        m = 2 * k
        # Interlacing a'_m < c_{k-1} < d_{k-2} < ... < d_1 < c_1 < a'_{m-1}
        lo, hi = float(apz[m - 1]), float(apz[m - 2])
        pts = np.linspace(lo, hi, 2 * k - 1)[1:-1]  # 2k-3 interior points ascending
        cs = pts[0::2][::-1]  # k-1 points descending
        ds = pts[1::2][::-1]  # k-2 points descending
        Q = np.poly1d(cs, r=True)
        P = eta * np.poly1d(ds, r=True) if len(ds) > 0 else np.poly1d([eta])
        Qp, Pp = np.polyder(Q), np.polyder(P)
        res = [float(P(c) / Qp(c)) for c in cs]
        check(all(r > 0 for r in res), f"m={m}: all {k-1} partial-fraction residues > 0 (min={min(res):.3e})")

        def Nf(u):
            ai, aip, _, _ = airy(u)
            return float(P(u) * ai + Q(u) * aip)

        def Df(u):
            p, q, pp, qp = float(P(u)), float(Q(u)), float(Pp(u)), float(Qp(u))
            return p * (p + qp) - q * (pp + u * q)

        xs = np.linspace(2.0, float(apz[m + k + 2]) - 1.0, 20000)
        ys = np.array([Nf(x) for x in xs])
        ts = [brentq(Nf, xs[i], xs[i + 1]) for i in range(len(xs) - 1) if ys[i] * ys[i + 1] < 0][: m + k + 1]
        T_idx = list(range(m - 1, m + k))
        ds_val = [Df(ts[n]) for n in T_idx]
        check(all(d > 0 for d in ds_val), f"m={m}: D(t_n) > 0 on t_m..t_{{m+{k}}} (min={min(ds_val):.3e})")
        om = [ds_val[i] / np.prod([(ts[n] - ts[j]) ** 2 for j in T_idx if j != n]) for i, n in enumerate(T_idx)]
        tau = sum(w * ts[n] for w, n in zip(om, T_idx)) / sum(om)
        check(ts[m + k - 1] < tau < ts[m + k - 2], f"m={m}: t_{{m+{k}}} < tau_N={tau:.4f} < t_{{m+{k-1}}}={ts[m+k-2]:.4f}")
        if m >= 6:
            check(tau < ts[m + 1], f"m={m}: tau_N={tau:.4f} < t_{{m+2}}={ts[m+1]:.4f} (second-gap test fails)")


def main() -> int:
    t_all = time.time()
    certify_line10()
    check_prop_al23_family()
    print(f"\nSUMMARY: {CHECKS_PASSED} passed, {CHECKS_FAILED} failed (total {time.time() - t_all:.2f}s)")
    return 0 if CHECKS_FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
