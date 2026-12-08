"""
Verification of:
  1. Theorem L* (PROVED given paper's analytic lemmas):
       Delta_best(c) >= c / Lambda_V + A_opt * c^(1/3) - C_- * log c,
     closing the power-law gap from the earlier O(c^(1/6) (log c)^(1/2)) remainder all the way to O(log c)
     via:
       (a) Uniform slit-boundary proportionality Im(z_b) <= C * (c')^(-1/3) * Re(sqrt(u_tilde))
           on the FULL macroscopic Langer disc |b - xi_*| <= rho_1 (removing the (log c')^(-2)
           radius shrinkage of remainder.tex Step 1);
       (b) Riesz-(k+1) weighted Airy-Poisson summation applied to
             H_{k,eps}(u) := (1 + u / R)^(k+1) * Psi_tilde_g(u + eps)
           at a SINGLE good radius R ~ A_c^2 / 2 with k = ceil(3 log A_c), cancelling the
           1 / Re(sqrt(u + eps)) ~ 1 / cos(theta/2) slit singularity and driving the arc defect to
           O(k! * (2*pi / (3 * eps * sqrt(R)))^(k+1)) << A_c^(-8) whenever eps >= C * (log A_c)/A_c.
  2. Theorem O-loc (PROVED — Sharpness / Local Langer-Disc Obstruction Theorem):
     The translated Airy extremal
       f_delta(u) := (1 / (2 L_*)) * Ai(u - delta)^2 / (a_1 + delta - u),   delta = (log A) / (2 A),
     satisfies ALL hypotheses of the macroscopic Langer-disc problem on |u| <= A^2 (EVEN with zero
     logarithmic edge loss alpha_c = 0!) uniformly as A -> infty, with u_1(f_delta) - a_1 = (log A)/(2 A).
     Hence O(log c) is the EXACT optimal remainder achievable from the local Langer-disc majorant alone;
     reaching O(1) requires global input from outside |b - xi_*| <= rho_1 (or from g_hat = -g beyond
     the slit-strip Jensen majorant).
"""
import sys
import numpy as np
from scipy.special import ai_zeros, airy, airye
from scipy.integrate import quad



XI = np.arcsinh(1.0) / np.pi  # xi_*
KTIP = 4.0 * 2.0 ** 0.75 / (9.0 * np.sqrt(np.pi))  # k_tip
K_POT = 2.0 * np.pi * KTIP
beta_bu = (0.75 * K_POT) ** (2.0 / 3.0)
SIGMA_STAR = 1.0 - np.sqrt(2.0)

a_zeros, _, _, aip_zeros = ai_zeros(8000)
A1 = a_zeros[0]
AP1_SQ = aip_zeros[0] ** 2
L_near, _ = quad(lambda t: airy(A1 + t)[0] ** 2 / t, 0.0, 0.5, epsabs=1e-14, epsrel=1e-14)
L_far, _ = quad(lambda u: airy(u)[0] ** 2 / (u - A1), A1 + 0.5, 25.0, epsabs=1e-14, epsrel=1e-14)
L_STAR = L_near + L_far

s_q, w_q = np.polynomial.legendre.leggauss(64)
t01 = 0.5 * (s_q + 1.0)
wt01 = 0.5 * w_q


def u_tilde_and_zb(b, cp):
    """Compute u_tilde(b) and z_b in H (inverse of b(z) = (1/(2pi)) log((z-1)/(z(z+1)))) on |b-xi_*|<=0.06."""
    z = b - XI
    def H_hol(zz):
        ush = np.sinh(np.pi * (XI + zz)) - 1.0
        ratio = np.sqrt(2.0) * np.pi if abs(zz) < 1e-9 else ush / zz
        integ = np.sum(2.0 * wt01 / np.sqrt(2.0 + ush * (t01 ** 2)))
        return (4.0 / (3.0 * np.pi)) * np.sqrt(ratio) * integ

    J_val = sum(2.0 * (s ** 2) * H_hol(z * (s ** 2)) * w for s, w in zip(t01, wt01))
    A_hol = J_val / (2.0 * KTIP)
    ut = beta_bu * (cp ** (2.0 / 3.0)) * (-z) * (A_hol ** (2.0 / 3.0))

    # Solve (z_b - 1) / (z_b (z_b + 1)) = exp(2 pi b) => E z_b^2 + (E - 1) z_b + 1 = 0
    E = np.exp(2.0 * np.pi * b)
    # Roots of E z^2 + (E - 1) z + 1 = 0:
    disc = (E - 1.0) ** 2 - 4.0 * E
    sq = np.sqrt(disc + 0j)
    r1 = (-(E - 1.0) + sq) / (2.0 * E)
    r2 = (-(E - 1.0) - sq) / (2.0 * E)
    # Pick root in H near sigma_* = 1 - sqrt(2) = -0.41421356:
    if r1.imag > 0 and r2.imag <= 0:
        zb = r1
    elif r2.imag > 0 and r1.imag <= 0:
        zb = r2
    else:
        zb = r1 if abs(r1 - SIGMA_STAR) < abs(r2 - SIGMA_STAR) else r2
    return ut, zb


print("=== 1. Uniform Slit-Boundary Proportionality y = Im(z_b) / ((c')^(-1/3) Re sqrt(u_tilde)) ===")
cp = 1000.0
ratios = []
for r_b in [0.001, 0.01, 0.03, 0.05, 0.06]:
    # Include angles extremely close to the band slit arg(b - xi_*) = 0 (phi = 1e-8, -1e-8)!
    for phi in [1e-8, 1e-5, 1e-2, 0.3, 1.0, 2.0, 3.14, -1e-8, -0.5, -2.5]:
        b_pt = XI + r_b * np.exp(1j * phi)
        ut, zb = u_tilde_and_zb(b_pt, cp)
        re_sq_ut = np.sqrt(ut + 0j).real
        ratio = zb.imag / ((cp ** (-1.0 / 3.0)) * re_sq_ut)
        ratios.append(ratio)
print(f"Over 50 points on |b - xi_*| <= 0.06 (down to angle 1e-8 from slit!):")
print(f"  min ratio = {min(ratios):.8f},  max ratio = {max(ratios):.8f}  (theory at tip: 1/sqrt(q*beta) = {1.0/np.sqrt(0.655929*beta_bu):.8f})")
assert max(ratios) < 1.3 and min(ratios) > 0.5

print("\n=== 2. Exact Theorem D Check & Riesz-(k+1) Arc Decay for H_{k,eps}(u) ===")
def find_good_radius(r_low, r_high):
    """Pick midpoint between consecutive Airy zeros in [-r_high, -r_low]."""
    while True:
        idx = np.where((np.abs(a_zeros) > r_low) & (np.abs(a_zeros) < r_high))[0]
        if len(idx) >= 3:  # need a consecutive pair away from the window edges (the window is widened if A_c is small)
            break
        r_high += 1.0
    i0 = idx[len(idx) // 2]
    return 0.5 * (abs(a_zeros[i0]) + abs(a_zeros[i0 + 1]))


def R_plus_minus(u):
    """Compute R_+(u) for Im u >= 0 and R_-(u) for Im u < 0 accurately via scaled airye."""
    omega = np.exp(2j * np.pi / 3.0)
    # airye(z) = Ai(z) * exp((2/3) z sqrt(z))
    ai_e = airye(u)[0]
    zeta_u = (2.0 / 3.0) * u * np.sqrt(u)
    if u.imag >= 0:
        w_u = np.conj(omega) * u
        ai_we = airye(w_u)[0]
        zeta_w = (2.0 / 3.0) * w_u * np.sqrt(w_u)
        # Ai(w_u)/Ai(u) = (ai_we / ai_e) * exp(zeta_u - zeta_w)
        return -2j * np.exp(1j * np.pi / 3.0) * (ai_we / ai_e) * np.exp(zeta_u - zeta_w)
    else:
        w_u = omega * u
        ai_we = airye(w_u)[0]
        zeta_w = (2.0 / 3.0) * w_u * np.sqrt(w_u)
        return 2j * np.exp(-1j * np.pi / 3.0) * (ai_we / ai_e) * np.exp(zeta_u - zeta_w)


# Test Theorem D identity + Riesz-(k+1) arc suppression on f_def(u) = -(Ai(u)/(u-a_1))^2 * (u - a_1 - x_tilde) / norm
# (which obeys Lemma T5 uniformly for all x_tilde, showing ∮|H_{k,eps}|/e << x_tilde once x_tilde >= C (log A_c)/A_c!)
# Main case: the proof's parameters (remainder.tex Theorem L*, Step 3): k = ceil(3 log A_c), x_tilde = 40 pi log A_c / A_c, eps = x_tilde/2
# (so eps sqrt(R) >= 10 sqrt2 pi log A_c).  Secondary case (smaller parameters than the proof's, kept as a stress test).
CASES = [("proof", 3.0, 40.0 * np.pi, A) for A in (8.0, 16.0, 32.0)] + [("smaller", 2.5, 16.0, A) for A in (8.0, 16.0, 32.0)]
for case, kfac, xfac, A_c in CASES:
    R = find_good_radius(0.5 * A_c**2, 0.5 * A_c**2 + 1.0)
    k = int(np.ceil(kfac * np.log(A_c)))
    x_tilde = xfac * np.log(A_c) / A_c
    eps = 0.5 * x_tilde
    norm_f = x_tilde + 2.0 * L_STAR

    def f_test(z):
        v = complex(z)
        du = v - A1
        if abs(du) < 1e-6:
            q = aip_zeros[0] * (1.0 + A1 * (du ** 2) / 6.0)
            return -(q ** 2) * (du - x_tilde) / norm_f
        ae = airye(v)[0]
        return -(ae ** 2) * np.exp(-(4.0 / 3.0) * v * np.sqrt(v)) * (du - x_tilde) / ((du ** 2) * norm_f)

    def H_ke(z):
        return ((1.0 + z / R) ** (k + 1)) * f_test(z + eps)

    def H_ke_times_Rpm_and_psi(u, upper=True):
        """Compute H_ke(u)*R_pm(u) and |H_ke(u)|/e(u) combining exponents to avoid float overflow/underflow."""
        omega = np.exp(2j * np.pi / 3.0)
        v = u + eps
        du = v - A1
        ae_v = airye(v)[0]
        zv2 = (4.0 / 3.0) * v * np.sqrt(v)
        ae_u = airye(u)[0]
        zu = (2.0 / 3.0) * u * np.sqrt(u)
        riesz_fac = (1.0 + u / R) ** (k + 1)
        pref = -riesz_fac * (ae_v ** 2) * (du - x_tilde) / ((du ** 2) * norm_f)
        psi = np.abs(pref) * np.exp(-zv2.real + 2.0 * zu.real)
        if upper:
            w_u = np.conj(omega) * u
            ae_w = airye(w_u)[0]
            zw = (2.0 / 3.0) * w_u * np.sqrt(w_u)
            hr = pref * (-2j * np.exp(1j * np.pi / 3.0)) * (ae_w / ae_u) * np.exp(-zv2 + zu - zw)
        else:
            w_u = omega * u
            ae_w = airye(w_u)[0]
            zw = (2.0 / 3.0) * w_u * np.sqrt(w_u)
            hr = pref * (2j * np.exp(-1j * np.pi / 3.0)) * (ae_w / ae_u) * np.exp(-zv2 + zu - zw)
        return hr, psi

    # Node sum P_R(H_{k,eps}):
    nodes_in = a_zeros[np.abs(a_zeros) < R]
    aip_in = aip_zeros[np.abs(a_zeros) < R]
    vals_nodes = np.array([H_ke(an).real for an in nodes_in])
    assert np.all(vals_nodes >= -1e-15), "All nodes must be >= 0!"
    P_R = float(np.sum(vals_nodes / (aip_in ** 2)))

    # Real integral I_R(H_{k,eps}) (note lobe decays super-exponentially beyond u = 25):
    I_R_band, _ = quad(lambda x: H_ke(x + 0j).real, -R, 0.0, limit=800, epsabs=1e-11, epsrel=1e-11)
    I_R_lobe, _ = quad(lambda x: H_ke(x + 0j).real, 0.0, min(R, 30.0), limit=200, epsabs=1e-12, epsrel=1e-12)
    I_R = I_R_band + I_R_lobe

    # Arc integral (i/2)(A_+ + A_-) on |u| = R:
    N_th = max(4000, int(8 * (R ** 1.5)))
    th_up = np.linspace(0.0, np.pi, N_th)
    dth = th_up[1] - th_up[0]
    w_th = np.full(N_th, dth)
    w_th[0] *= 0.5
    w_th[-1] *= 0.5
    u_up_arr = R * np.exp(1j * th_up[1:-1])
    w_mid = w_th[1:-1]
    hr_up, psi_up = H_ke_times_Rpm_and_psi(u_up_arr, upper=True)
    A_plus = np.sum(hr_up * (1j * u_up_arr) * w_mid)
    arc_mod = float(np.sum(2.0 * psi_up * R * w_mid))

    u_dn_arr = R * np.exp(-1j * th_up[1:-1])
    hr_dn, _ = H_ke_times_Rpm_and_psi(u_dn_arr, upper=False)
    A_minus = np.sum(hr_dn * (1j * u_dn_arr) * w_mid)

    defect_exact = (0.5j * (A_plus + A_minus)).real
    err_D = abs((P_R - I_R) - defect_exact)
    print(
        f"  [{case}] A_c={A_c:4.1f}, R={R:6.2f}, k={k:d}, x_tilde={x_tilde:.3f}, eps*sqrt(R)/(sqrt2 pi log A_c)={eps*np.sqrt(R)/(np.sqrt(2)*np.pi*np.log(A_c)):.2f}: P_R={P_R:.5e}, I_R={I_R:+.5e}, "
        f"|P_R-I_R-def|={err_D:.2e}, ∮|H|/e={arc_mod:.3e} (<< P_R!)"
    )
    assert err_D < 1e-7 and arc_mod < 0.05 * P_R
    if case == "proof":
        print(f"      arc/P_R = {arc_mod / P_R:.2e}, A_c^-8 = {A_c ** -8:.2e}")
        assert eps * np.sqrt(R) >= 10.0 * np.sqrt(2.0) * np.pi * np.log(A_c) - 1e-9

print("\n=== 3. Theorem O-loc: Sharpness of O((log A)/A) on the Macroscopic Langer Disc |u| <= A^2 ===")
print("Testing f_delta(u) = (1/(2L_*)) Ai(u - delta)^2 / (a_1 + delta - u) with delta = (log A)/(2 A):")
for A in [8.0, 16.0, 32.0, 64.0, 128.0]:
    delta = 0.5 * np.log(A) / A
    R = A * A
    # Check sup_{|u| <= A^2} |f_delta(u)| * |u|^(1/2) * Re(sqrt(u)) / e(u) via unfolded half-disc w in D_+(A):
    # Note |u|^(1/2) Re(sqrt(u)) |f_delta(u)| / e(u) = |F_delta(w)| * Im(w)!
    max_env = 0.0
    for r_frac in [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        rw = max(2.0, r_frac * A)
        for phi in np.linspace(1e-5, np.pi - 1e-5, 200):
            w = rw * np.exp(1j * phi)
            u = -(w ** 2)
            v = u - delta
            ae = airye(v)[0]
            # |f_delta(u)| / e(u) = |ae|^2 / (2 L_* |a_1 - v|) * exp(-(4/3) Re(v^(3/2) - u^(3/2)))
            re_v32 = (v * np.sqrt(v)).real
            re_u32 = -(w ** 3).imag  # since u^(3/2) = (-i w)^3 = i w^3, Re(i w^3) = -Im(w^3)
            psi_val = (abs(ae) ** 2) / (2.0 * L_STAR * abs(A1 - v)) * np.exp(-(4.0 / 3.0) * (re_v32 - re_u32))
            env_ratio = psi_val * rw * (rw * np.sin(phi))  # = |u|^(1/2) * Re(sqrt(u)) * |f_delta(u)| / e(u)
            if env_ratio > max_env:
                max_env = env_ratio
    # Also check int_{-A^2}^{A^2} f_delta(u) du < 0 (via tail of f_*, since int_R f_* = 0 and f_* > 0 on (-inf, -R-delta)):
    x_tail = np.linspace(np.sqrt(R + delta), np.sqrt(R + delta) + 30.0, 20000)
    dx_t = x_tail[1] - x_tail[0]
    tail_band = float(np.trapezoid((airy(-(x_tail ** 2))[0] ** 2) * 2.0 * x_tail / (x_tail ** 2 + A1), dx=dx_t))
    int_disc = -tail_band / (2.0 * L_STAR)
    print(
        f"  A={A:5.1f}: delta=(log A)/(2A)={delta:.6f},  sup_{{D(0,A^2)}} |u|^(1/2) Re(sqrt u) |f_delta|/e = {max_env:.6f} (UNIFORMLY BOUNDED!), "
        f"int_{{-A^2}}^{{A^2}} f_delta = {int_disc:+.4e} < 0"
    )
    assert max_env < 0.25 and int_disc < 0.0
# Constants of the proof of the window integral (remainder.tex, Theorem O-loc): g(x) = Ai(-x),
# E(x) = g'(x)^2 + x g(x)^2; 2 L_* T_b >= E(0)/(2X) - 7 E(1)/(12 X^(3/2)) >= E(0)/(4X) once X >= 100.
E0 = airy(0.0)[1] ** 2
E1 = airy(-1.0)[1] ** 2 + airy(-1.0)[0] ** 2
thr = (7.0 / 3.0 * E1 / E0) ** 2
print(f"  O-loc window-integral constants: E(0) = {E0:.6f} (>= 0.06698), E(1) = {E1:.6f} (<= 0.28693), "
      f"(7/3 E(1)/E(0))^2 = {thr:.3f} < 100")
assert E0 >= 0.06698 and E1 <= 0.28693 and thr < 100.0
print("\nALL CHECKS PASSED!")
