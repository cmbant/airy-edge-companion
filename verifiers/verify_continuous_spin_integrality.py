"""Verifier for the continuous-spin integer-degeneracy theorem (Theorem INT-7, Lemmas INT-7A--7C) in
integrality_spin.tex, and for the elementary slack inequalities in the slack form
(s4:eSlack) of Theorem S4 in spinning_s4.tex.
# log: verify_continuous_spin_integrality.txt

Checks:
(1a) Exact symbolic factorisation of V_1(r) and high-precision arithmetic for Lemma INT-7A:
     iint_{[0,inf)^2} |Phi| W_{1/8} <= 50 a^(-1/7) M_2[Phi] for all a >= 13/4 (c >= 40).
(1b) Numerical regression against shifted-Gaussian Fourier-odd tests Phi_{R,eps} (Proposition SD-J family):
     J[Phi]/M_2[Phi] grows with R while I_{1/8}[Phi]/(50 a^(-1/7) M_2[Phi]) stays strictly < 1.
(2)  Slack form of Theorem S4 (vacuum-slack hypothesis Phi_vac >= -n^{-1}): elementary threshold inequalities n^{-1} <= n^{-2/3}(log n)^{2/3}
     and 1/2 - 1/(2n) >= 1/3 for n >= 39, and Langer chart slope 2 xi_* / (3 beta).
(3)  Combinatorial simulation of the staircase support X, fine/coarse shell order, 2h x 2h square
     containment, and exact per-cell borrow counts across the fine phase, fine-to-coarse transition
     (k = K_0 -> K_0 + 1), and coarse phase for T in {10, 50, 200}.
(4)  Exact symbolic square 2 r^2 + 8 - (r+2)^2 = (r-2)^2 >= 0, uniform reserve-floor
     bound and global exterior repair inequalities on a grid including remote shells, at
     both ends T = 0.30 a and T = 0.32 a of the range of T_log assumed in the proof.
(5)  Numerical check of Lemma INT-7C's 2D cosine transform moment-decay bound (int:r2d-bound) on an
     explicit zero-bi-degree-moment 2D measure eta supported on [a_L, a_L+2] x [a_R, a_R+2].

Class: exact symbolic (1a factorisation, 4 square identity), high-precision arithmetic (1a constants,
2, 4 constants), finite exact combinatorial simulation (3), numerical evidence (1b, 4 grid, 5).
"""
import math
import mpmath as mp
import sympy as sp

mp.mp.dps = 60
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" | " + info if info else ""))


# ---------------------------------------------------------------------------
# (1a) Lemma INT-7A: exact symbolic V_1 factorisation and weighted Holder constant
# ---------------------------------------------------------------------------
a_s, r_s = sp.symbols("a r", positive=True)
A_s = sp.sqrt(a_s) + sp.sqrt(a_s - 2)
V1_def = sp.cosh(2 * sp.pi * sp.sqrt(a_s) * r_s) - sp.cosh(2 * sp.pi * sp.sqrt(a_s - 2) * r_s)
V1_prod = 2 * sp.sinh(sp.pi * A_s * r_s) * sp.sinh(2 * sp.pi * r_s / A_s)
V1_exp = (
    sp.Rational(1, 2)
    * (1 - sp.exp(-2 * sp.pi * A_s * r_s))
    * (1 - sp.exp(-4 * sp.pi * r_s / A_s))
    * sp.exp(2 * sp.pi * sp.sqrt(a_s) * r_s)
)
# Substitute a = (u^2 + 2)^2 / (4 u^2) so sqrt(a) = (u^2+2)/(2u), sqrt(a-2) = (u^2-2)/(2u), A = u
u_s = sp.symbols("u", positive=True)
subs_u = {sp.sqrt(a_s): (u_s**2 + 2) / (2 * u_s), sp.sqrt(a_s - 2): (u_s**2 - 2) / (2 * u_s)}
diff1 = sp.simplify((V1_def - V1_prod).subs(subs_u).rewrite(sp.exp))
diff2 = sp.simplify((V1_def - V1_exp).subs(subs_u).rewrite(sp.exp))
check("(1a-i) Symbolic V_1(r) factorisation identities", diff1 == 0 and diff2 == 0)

# From the common weighted Holder estimate of S2.4 at theta=1/8, p=2/7.
a_min = mp.mpf(13) / 4
p = mp.mpf(2) / 7
holder_const = mp.mpf("3.2") ** (1 - p) / 4 * (2 ** (1 + p / (1-p)) * (5 + 10/mp.pi)) ** (2*(1-p))
# 1-exp(-x) >= x/(1+x), and a/(a+2*pi) is increasing in a.
v1_const_lb = (1 - mp.exp(-2*mp.pi)) * 2*mp.pi*a_min/(a_min+2*mp.pi)
check(
    "(1a-ii) INT-7A: weighted Holder constant < 50 and lower-weight factor >= 1/a",
    holder_const < 50 and v1_const_lb >= 1,
    f"C={mp.nstr(holder_const, 10)}, weight margin={mp.nstr(v1_const_lb, 10)}",
)

# ---------------------------------------------------------------------------
# (1b) Numerical regression on Proposition SD-J shifted-Gaussian Fourier-odd family
# ---------------------------------------------------------------------------
with mp.workdps(30):
    a_reg = mp.mpf(5)
    sa_reg = mp.sqrt(a_reg)
    sa2_reg = mp.sqrt(a_reg - 2)

    def V1_num(r):
        return mp.cosh(2 * mp.pi * sa_reg * r) - mp.cosh(2 * mp.pi * sa2_reg * r)

    def W18_num(r):
        return mp.cosh(mp.pi * sa_reg * r / 2)

    def gauss_int_exp(alpha, R0, beta):
        # int_{-inf}^inf exp(-pi * alpha * (r - R0)^2) * exp(beta * r) dr
        # = alpha^{-1/2} * exp(beta * R0 + beta^2 / (4 * pi * alpha))
        return mp.exp(beta * R0 + beta**2 / (4 * mp.pi * alpha)) / mp.sqrt(alpha)

    def gauss_V1_int(alpha, R0):
        # int_{-inf}^inf exp(-pi*alpha*(r-R0)^2) * (cosh(2pi sqrt(a) r) - cosh(2pi sqrt(a-2) r)) dr
        b1 = 2 * mp.pi * sa_reg
        b2 = 2 * mp.pi * sa2_reg
        return mp.mpf("0.5") * (
            gauss_int_exp(alpha, R0, b1)
            + gauss_int_exp(alpha, R0, -b1)
            - gauss_int_exp(alpha, R0, b2)
            - gauss_int_exp(alpha, R0, -b2)
        )

    def gauss_cosh_int(alpha, R0, b):
        return mp.mpf("0.5") * (gauss_int_exp(alpha, R0, b) + gauss_int_exp(alpha, R0, -b))

    # For f(rL, rR) = (e^{-pi(rL-R)^2} + e^{-pi(rL+R)^2}) * (1/eps) e^{-pi rR^2 / eps^2} + swap,
    # Phi = f - f_hat is D4-invariant and Fourier-odd. Using triangle inequalities:
    # M2[f] = 2 * (2 * gauss_V1_int(1, R)) * (gauss_V1_int(1/eps^2, 0) / eps)
    # (note f >= 0); f_hat has |f_hat| <= 2 * 2 e^{-pi sL^2} e^{-pi eps^2 sR^2} + swap, so we upper-bound
    # M2[f_hat] and I_{1/8}[Phi] rigorously for this family and lower-bound M2[Phi] >= M2[f] - M2[f_hat]
    # and J[Phi] >= J[f] - J[f_hat].
    sdj_ok = True
    sdj_ratios_J = []
    sdj_ratios_W = []
    for R_val in (6, 12, 24):
        eps_val = mp.sqrt(sa_reg / R_val)  # pi a / eps^2 = pi sqrt(a) R << 2 pi sqrt(a) R
        M2_f = 4 * gauss_V1_int(1, R_val) * (gauss_V1_int(1 / eps_val**2, 0) / eps_val)
        M2_fhat_ub = 4 * gauss_V1_int(1, 0) * gauss_V1_int(eps_val**2, 0)
        J_f = 4 * gauss_cosh_int(1, R_val, 2 * mp.pi * sa_reg) * (gauss_cosh_int(1 / eps_val**2, 0, 2 * mp.pi * sa_reg) / eps_val)
        J_fhat_ub = 4 * gauss_cosh_int(1, 0, 2 * mp.pi * sa_reg) * gauss_cosh_int(eps_val**2, 0, 2 * mp.pi * sa_reg)
        I18_f = 4 * gauss_cosh_int(1, R_val, mp.pi * sa_reg / 2) * (gauss_cosh_int(1 / eps_val**2, 0, mp.pi * sa_reg / 2) / eps_val)
        I18_fhat_ub = 4 * gauss_cosh_int(1, 0, mp.pi * sa_reg / 2) * gauss_cosh_int(eps_val**2, 0, mp.pi * sa_reg / 2)
        M2_lb = M2_f - M2_fhat_ub
        J_lb = J_f - J_fhat_ub
        I18_ub = I18_f + I18_fhat_ub
        # Quadrant integral is (1/4) I18
        ratio_J = J_lb / M2_lb
        ratio_W = (I18_ub / 4) / (50 * a_reg ** (-mp.mpf(1)/7) * M2_lb)
        sdj_ok &= M2_lb > 0 and ratio_W < 1
        sdj_ratios_J.append(float(ratio_J))
        sdj_ratios_W.append(float(ratio_W))
    sdj_ok &= sdj_ratios_J[0] < sdj_ratios_J[1] < sdj_ratios_J[2]
check(
    "(1b) SD-J shifted-Gaussian regression: J/M2 grows while quadrant I_{1/8}/(50 a^(-1/7) M2) << 1",
    sdj_ok,
    f"J/M2={[round(x, 2) for x in sdj_ratios_J]}, W18_ratio={[f'{x:.2e}' for x in sdj_ratios_W]}",
)

# ---------------------------------------------------------------------------
# (2) Slack form of Theorem S4: vacuum-slack thresholds & Langer slope
# ---------------------------------------------------------------------------
xi_s = mp.asinh(1) / mp.pi
xi_bar = xi_s**2 / 3
K_tip = mp.mpf(8) / 9 * mp.sqrt(2 * mp.sqrt(2) * mp.pi)
beta_s = (3 * K_tip / 4) ** (mp.mpf(2) / 3)
langer_slope = 2 * xi_s / (3 * beta_s)  # = l_V
slack_ok = all(1 / n <= n ** (-2 / 3) * (math.log(n) ** (2 / 3)) and 0.5 - 1 / (2 * n) >= 1 / 3 for n in (39, 40, 100, 10**6))
check(
    "(2) Slack form of Theorem S4: elementary slack inequalities (n >= 39) & Langer slope l_V = 2 xi_*/(3 beta)",
    slack_ok and abs(langer_slope - mp.mpf("0.118326345162812")) < 1e-12,
    f"l_V={mp.nstr(langer_slope, 12)}",
)

# ---------------------------------------------------------------------------
# (3) Combinatorial simulation of staircase X, shell order, and borrow counts
# ---------------------------------------------------------------------------
def simulate_staircase(T_val):
    R_star = math.ceil(math.sqrt(2 * T_val)) + 1
    N0 = math.ceil(4 * math.sqrt(2 * T_val))
    h0 = 1.0 / N0
    p0 = math.floor(N0 * math.sqrt(T_val)) - 1
    assert p0 >= 0
    K0 = N0 * R_star - p0

    # Fine index set I0 inside Q_{R_star + 2} (we check up to R_star + 2 in fine coordinates too)
    # A half-open fine square [p*h0, (p+1)*h0) x [q*h0, (q+1)*h0) meets {rL^2 + rR^2 >= 2T}
    # iff its supremum corner ((p+1)*h0)^2 + ((q+1)*h0)^2 > 2T (actually >= 2T since we test closure/half-open;
    # for half-open [ph0, (p+1)h0)^2, sup is ((p+1)h0)^2 + ((q+1)h0)^2, attained in closure, so strictly > 2T
    # guarantees intersection with {rL^2+rR^2 >= 2T}). Wait: test exact condition:
    # C_{p,q} intersects {rL^2+rR^2 >= 2T} iff ((p+1)*h0)^2 + ((q+1)*h0)^2 > 2T (strict because C_{p,q} is half-open).
    def in_I0(p, q):
        return (p + 1) ** 2 + (q + 1) ** 2 > 2 * T_val * (N0**2)

    # 1. Verify Q_{p0 * h0}^- disjoint from X: max (p,q) in Q_{p0*h0}^- is (p0-1, p0-1)
    q0_empty = not in_I0(p0 - 1, p0 - 1) if p0 >= 1 else True
    # 2. Verify X subset {rL^2 + rR^2 >= 2T - 1}: check min corner (p*h0)^2 + (q*h0)^2 for all (p,q) in I0 near boundary
    min_r2_excess = float("inf")
    upward_ok = True
    ext_in_X = True
    for p in range(N0 * (R_star + 1)):
        for q in range(N0 * (R_star + 1)):
            if in_I0(p, q):
                r2_min = (p * h0) ** 2 + (q * h0) ** 2
                if r2_min - (2 * T_val - 1) < min_r2_excess:
                    min_r2_excess = r2_min - (2 * T_val - 1)
                if not (in_I0(p + 1, q) and in_I0(p, q + 1) and in_I0(p + 1, q + 1)):
                    upward_ok = False
            else:
                if max(p, q) >= N0 * R_star:
                    ext_in_X = False

    # 3. Track borrow counts on fine grid (for k = 1..K0) and on coarse grid (for k = K0+1..K0+4)
    # Fine grid cells (p, q) for p, q < N0 * (R_star + 1)
    max_same_shell_borrow = 0.0
    max_next_shell_borrow = 0.0
    containment_ok = True

    # Fine phase: k = 1..K0, M = p0 + k - 1
    # Store fine-cell borrows from previous shell k-1 into shell k
    prev_fine_borrow = {}  # (p, q) -> total borrow fraction from earlier shell
    for k in range(1, K0 + 1):
        M = p0 + k - 1
        r_prev = M * h0
        r_next = (M + 2) * h0 if k < K0 else (R_star + 1.0)
        # Shell order: vertical (M, 0..M-1), horizontal (0..M-1, M), corner (M, M)
        shell_cells = [(M, q) for q in range(M)] + [(p, M) for p in range(M)] + [(M, M)]
        same_borrow = {}
        next_borrow = {}
        for p, q in shell_cells:
            if not in_I0(p, q):
                continue
            # Check containment of C_tilde = [p*h0, (p+2)*h0] x [q*h0, (q+2)*h0] in X cap (Q_{r_next} \ Q_{r_prev}^-)
            if not (in_I0(p + 1, q) and in_I0(p, q + 1) and in_I0(p + 1, q + 1)):
                containment_ok = False
            if (p + 2) * h0 > r_next + 1e-12 or (q + 2) * h0 > r_next + 1e-12:
                containment_ok = False
            if max(p, q) * h0 < r_prev - 1e-12:
                containment_ok = False
            # Check C_{p+1, q+1} lies strictly in L_{k+1}
            if max(p + 1, q + 1) != M + 1:
                containment_ok = False
            # Record borrows: 1/16 on (p+1,q) and (p,q+1); up to 1/8 on (p+1,q+1)
            for nb, wt in [((p + 1, q), 1 / 16), ((p, q + 1), 1 / 16), ((p + 1, q + 1), 1 / 8)]:
                if max(nb) == M:
                    same_borrow[nb] = same_borrow.get(nb, 0.0) + wt
                elif max(nb) == M + 1:
                    next_borrow[nb] = next_borrow.get(nb, 0.0) + wt
                else:
                    containment_ok = False
        if same_borrow:
            max_same_shell_borrow = max(max_same_shell_borrow, max(same_borrow.values()))
        if next_borrow:
            max_next_shell_borrow = max(max_next_shell_borrow, max(next_borrow.values()))
        prev_fine_borrow = next_borrow

    # Transition check at k = K0 + 1: every point of L_{K0+1} has at most max(prev_fine_borrow) <= 3/16
    # borrowed during shell K0, and coarse shells k = K0+1 .. K0+4 borrow <= 1/8 within shell and <= 3/16 into next shell
    transition_borrow = max(prev_fine_borrow.values()) if prev_fine_borrow else 0.0
    for k_off in range(4):
        M = R_star + k_off
        shell_cells = [(M, q) for q in range(M)] + [(p, M) for p in range(M)] + [(M, M)]
        same_b = {}
        next_b = {}
        for p, q in shell_cells:
            if max(p + 1, q + 1) != M + 1:
                containment_ok = False
            for nb, wt in [((p + 1, q), 1 / 16), ((p, q + 1), 1 / 16), ((p + 1, q + 1), 1 / 8)]:
                if max(nb) == M:
                    same_b[nb] = same_b.get(nb, 0.0) + wt
                elif max(nb) == M + 1:
                    next_b[nb] = next_b.get(nb, 0.0) + wt
                else:
                    containment_ok = False
        max_same_shell_borrow = max(max_same_shell_borrow, max(same_b.values()))
        max_next_shell_borrow = max(max_next_shell_borrow, max(next_b.values()))

    return (
        q0_empty
        and upward_ok
        and ext_in_X
        and containment_ok
        and min_r2_excess >= -1e-12
        and max_same_shell_borrow <= 1 / 8 + 1e-12
        and max_next_shell_borrow <= 3 / 16 + 1e-12
        and transition_borrow <= 3 / 16 + 1e-12
    ), (K0, min_r2_excess, max_same_shell_borrow, max_next_shell_borrow, transition_borrow)


sim_ok = True
sim_msgs = []
for T_v in (10, 50, 200):
    res, info = simulate_staircase(T_v)
    sim_ok &= res
    sim_msgs.append(f"T={T_v}:K0={info[0]},same<={info[2]:.4f},next<={info[3]:.4f},trans<={info[4]:.4f}")
check("(3) Staircase X, shell order, containment & borrow invariants (T=10,50,200)", sim_ok, "; ".join(sim_msgs))

# ---------------------------------------------------------------------------
# (4) Step 2 analytic inequalities: square identity, monotonicity, exterior bounds
# ---------------------------------------------------------------------------
rr_s = sp.symbols("r", real=True)
sq_id = sp.expand(2 * rr_s**2 + 8 - (rr_s + 2) ** 2 - (rr_s - 2) ** 2)
check("(4a) Exact identity 2 r^2 + 8 - (r+2)^2 = (r-2)^2 >= 0", sq_id == 0)

gap_exp = mp.sqrt(2) * mp.asinh(1)
c12_xibar = 12 * xi_bar
# For S=a+R^2, log(S)/S^(1/6) has a global maximum 6/e. The direct factor 4/sqrt(a) is
# <= a^(-1/3) only for a>=4^6; use that threshold for the uniform analytic inequalities.
a_asym = mp.mpf(4)**6
ratio_uniform = 2*mp.pi*mp.e/300 * 6/mp.e
log_shell_ratio = max(
    (1+x)*(math.log(a)+math.log1p(x*x))/((1+x*x)*math.log(a))
    for a in (8, 300, 10000) for x in (0, .01, .1, 1, 10, 1000, 1e6, 1e12)
)
check(
    "(4b) Step 2 constants: fold exponent, uniform inverse and direct Taylor ratios",
    abs(gap_exp - mp.mpf("1.24645048028")) < 1e-10
    and abs(c12_xibar - mp.mpf("0.3148330438")) < 1e-9
    and ratio_uniform < 1 and log_shell_ratio <= 2
    and 4/a_asym**(mp.mpf(1)/2) <= a_asym**(-mp.mpf(1)/3) + mp.eps,
    f"gap_exp={mp.nstr(gap_exp,10)}, inverse ratio margin={mp.nstr(ratio_uniform,5)}, shell ratio={log_shell_ratio:.5f}",
)

# Grid check of Step 2 reserve floor and two global exterior repair bounds for a >= 300
grid_ok = True
min_margin_W0 = float("inf")
min_margin_int = float("inf")
min_margin_direct = float("inf")
for a_v, t_frac in [(a_, f_) for a_ in (300, 1000, 5000, 20000) for f_ in (0.30, 0.32)]:
    c_p = 12 * a_v
    # the proof assumes 0.30 a <= T_log <= 0.32 a: test both endpoints
    T_v = t_frac * a_v
    R_star = math.ceil(math.sqrt(2 * T_v)) + 1
    N0 = math.ceil(4 * math.sqrt(2 * T_v))
    h0 = 1.0 / N0
    p0 = math.floor(N0 * math.sqrt(T_v)) - 1
    K0 = N0 * R_star - p0
    log_delta = -math.log(600) - (6/7) * math.log(a_v)

    test_ks = [1, max(1, K0 // 2), K0, K0 + 1, K0 + 5, K0 + 50, K0 + 500, K0 + 10**6, K0 + 10**9]
    for k in test_ks:
        if k <= K0:
            r_prev = (p0 + k - 1) * h0
            r_next = (p0 + k + 1) * h0 if k < K0 else (R_star + 1.0)
            h_k = h0
        else:
            r_prev = R_star + (k - K0 - 1)
            r_next = R_star + (k - K0 + 1)
            h_k = 1.0
        R = max(R_star + 1.0, r_next)
        S = a_v + R * R
        M_k = math.ceil(300 * S / math.log(S))
        m_k = M_k + 1

        # Reserve floor log(W0 / (32 (M_k+1)^(13/2)))
        r_sum_lb = max(math.sqrt(2 * T_v - 1), r_prev)
        log_W18_lb = (math.pi / 2) * math.sqrt(a_v) * r_sum_lb - math.log(4)
        log_W0 = -math.log(16) + log_delta + 2 * math.log(h_k) + log_W18_lb
        log_req = math.log(32) + (13/2) * math.log(M_k + 1)
        min_margin_W0 = min(min_margin_W0, log_W0 - log_req)

        # Counting bound log E_k
        log_Ek = math.log(5 * R) + 6 * math.pi * a_v + 4 * math.pi * math.sqrt(a_v) * R
        # Target log(2^{-k-4} delta(a))
        log_tgt = -(k + 4) * math.log(2) + log_delta

        # (1) Interior-inverse term (using W_{1/8} >= 1)
        log_Ainv = math.log(256 * math.pi**2) + 4 * math.log(R) + 8 * math.pi * R * R
        log_int = math.log(96 * R * R) + log_Ainv + log_Ek + m_k * math.log(2 * math.pi * math.e * R / m_k)
        min_margin_int = min(min_margin_int, log_tgt - log_int)

        # (2) Global direct term. Its cost uses H=a+sqrt(a)R, not S; H log S <= 2 S log a.
        log_direct = math.log(48) + log_Ek + m_k*math.log(4/math.sqrt(a_v))
        min_margin_direct = min(min_margin_direct, log_tgt - log_direct)

grid_ok = min(min_margin_W0, min_margin_int, min_margin_direct) > 0
check(
    "(4c) Step 2 reserve-floor and global repair margins positive on grid (a >= 300, T = 0.30 a and 0.32 a)",
    grid_ok,
    f"min log-margins: W0={min_margin_W0:.1f}, int={min_margin_int:.1f}, direct={min_margin_direct:.1f}",
)

# (4d) The common fine/coarse lower bound with Y=max(sqrt(a),r_prev).
# W0 >= a^(-13/7) exp(pi sqrt(a) Y/4)/960000 and M+1 <= 3002 Y^2.
uniform_margin = min(
    math.pi/4*math.sqrt(a)*Y - (13/7)*math.log(a) - math.log(960000)
    - math.log(32) - (13/2)*math.log(3002*Y*Y)
    for a in (300, 1000, 5000, 20000)
    for Y in (math.sqrt(a)*z for z in (1, 2, 10, 100, 10**6))
)
check("(4d) Uniform reserve floor (both phases, including remote shells)",
      uniform_margin > 0, f"min log-margin={uniform_margin:.1f}")

# ---------------------------------------------------------------------------
# (5) Numerical check of Lemma INT-7C's 2D cosine moment-decay bound
# ---------------------------------------------------------------------------
with mp.workdps(50):
    M_t = 12
    m_t = M_t + 1
    # 1D Chebyshev-Lobatto alternating measure annihilating polynomials of deg <= M_t on [0, 2]
    n_p = M_t + 2
    pts_1d = [1 + mp.cos(j * mp.pi / (n_p - 1)) for j in range(n_p)]
    w_raw = [((-1) ** j) * (mp.mpf("0.5") if j in (0, n_p - 1) else mp.mpf(1)) for j in range(n_p)]
    w_1d = [w / sum(abs(x) for x in w_raw) for w in w_raw]
    # Build 2D signed measure eta = (eta_1 x delta_{aR+1}) on [aL, aL+2] x [aR, aR+2]
    # (annihilates all P(sL, sR) with deg_{sL} <= M_t, hence all bi-degree <= (M_t, M_t))
    aL_t, aR_t = mp.mpf("2.5"), mp.mpf("1.0")
    sL_pts = [aL_t + x for x in pts_1d]
    # Also test tensor product eta_1 x eta_1 (nonzero TV=1, annihilates bi-degree <= (M_t, M_t))
    sR_pts = [aR_t + y for y in pts_1d]
    io4r_ok = True
    io4r_info = []
    for rL_v, rR_v in [(mp.mpf("0.1"), mp.mpf("0.15")), (mp.mpf("0.3"), mp.mpf("0.05")), (mp.mpf("1.5"), mp.mpf("0.2")), (mp.mpf("0.1"), mp.mpf("1.5")), (mp.mpf("1.5"), mp.mpf("2.0"))]:
        # H_2D[eta](rL, rR) = 4 * (sum w_i cos(2pi rL sL_i)) * (sum w_j cos(2pi rR sR_j)) for eta = eta_1 x eta_1
        # and 4 * (sum w_i cos(2pi rL sL_i)) * cos(2pi rR (aR+1)) for eta = eta_1 x delta
        cL = sum(w_1d[i] * mp.cos(2 * mp.pi * rL_v * sL_pts[i]) for i in range(n_p))
        cR = sum(w_1d[j] * mp.cos(2 * mp.pi * rR_v * sR_pts[j]) for j in range(n_p))
        val_prod = abs(4 * cL * cR)
        val_semi = abs(4 * cL * mp.cos(2 * mp.pi * rR_v * (aR_t + 1)))
        x_b = min(mp.mpf(1), (2 * mp.pi * mp.e * rL_v / m_t) ** m_t)
        y_b = min(mp.mpf(1), (2 * mp.pi * mp.e * rR_v / m_t) ** m_t)
        bnd = 8 * (x_b + y_b)
        io4r_ok &= val_prod <= bnd and val_semi <= bnd
        io4r_info.append(f"({float(rL_v)},{float(rR_v)}): {mp.nstr(max(val_prod, val_semi), 3)} <= {mp.nstr(bnd, 3)}")
check("(5) Lemma INT-7C 2D cosine moment-decay bound (M=12, two test measures)", io4r_ok, "; ".join(io4r_info))

print("ALL_CHECKS_PASSED" if ok else "SOME_CHECKS_FAILED")
raise SystemExit(0 if ok else 1)
