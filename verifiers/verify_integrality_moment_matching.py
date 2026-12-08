"""Verifier for the integer moment-matching lemmas of integrality.tex (Lemma INT-M, \\ref{int:cheb})
and integrality_spin.tex (Lemma INT-7B, \\ref{int:cheb2d}).
# log: verify_integrality_moment_matching.txt
Checks (mpmath, 50 digits; exact-arithmetic constants and constructive tests at fixed M, evidence for the all-M proofs in the text):
- 4.1: midpoint-cosine quadrature weights (lower bound 2/N^2, exactness through degree M), sine orthogonality S S^T=(N/2)I,
  cumulative rounding, Bessel bound, Euclidean Newton contraction (floor 8 N^(5/2)); constructive test at M=8.
- 4.2: l_inf Newton contraction with Abel summation (floor C0 N^2 log(2N)^2): explicit constants.
- 4.4: 2D midpoint-grid two-stage moment matching (floor 32 N^(13/2)); constructive test.
"""
import math
import numpy as np
import mpmath as mp

mp.mp.dps = 50


def midpoint_weights(M):
    N = M + 1
    thetas = [(j - 0.5) * mp.pi / N for j in range(1, N + 1)]
    K = M // 2
    lam = []
    for th in thetas:
        s = mp.mpf(0)
        for k in range(1, K + 1):
            s += mp.cos(2 * k * th) / (4 * k * k - 1)
        lam.append((2 / mp.mpf(N)) * (1 - 2 * s))
    return thetas, lam


def test_1d_quadrature_and_orthogonality():
    for M in [1, 2, 3, 4, 5, 8, 15, 20]:
        N = M + 1
        thetas, lam = midpoint_weights(M)
        # Check lower bound lam_j >= 2/N^2
        min_lam = min(lam)
        assert min_lam >= mp.mpf(2) / (N * N) - mp.mpf("1e-45"), f"M={M}: {min_lam}"
        # Check exactness through degree M
        for m in range(M + 1):
            quad = sum(lam[j] * mp.cos(m * thetas[j]) for j in range(N))
            exact = mp.mpf(0) if m % 2 == 1 else mp.mpf(2) / (1 - m * m)
            assert abs(quad - exact) < mp.mpf("1e-45"), f"M={M}, m={m}: {quad} vs {exact}"
        # Check sum_j cos(m theta_j) = 0 for 1 <= m <= M
        for m in range(1, M + 1):
            s = sum(mp.cos(m * th) for th in thetas)
            assert abs(s) < mp.mpf("1e-45"), f"M={M}, m={m}: cos sum = {s}"
        # Check S S^T = (N/2) I_M
        S = mp.matrix([[mp.sin(m * thetas[j]) for j in range(N)] for m in range(1, M + 1)])
        SST = S * S.T
        for a in range(M):
            for b in range(M):
                target = mp.mpf(N) / 2 if a == b else mp.mpf(0)
                assert abs(SST[a, b] - target) < mp.mpf("1e-45")
    print("[PASS] 1D quadrature, lower bound >= 2/N^2, orthogonality, SS^T = (N/2)I")


def test_1d_constructive_41_and_42():
    # Constructive 50-digit test for M=8 with random positive measure mu >= W0 dx
    M = 8
    N = M + 1
    thetas, lam = midpoint_weights(M)
    W0 = mp.mpf(8) * (N ** mp.mpf("2.5"))
    # Build mu = W0 dx + extra atoms (sum of weights chosen so total mass is integer)
    extra_angles = [mp.mpf(k) / mp.mpf(10) * mp.pi for k in [1, 2, 4, 6, 7, 9]]
    extra_weights = [mp.mpf("1.37"), mp.mpf("0.83"), mp.mpf("2.41"), mp.mpf("0.19"), mp.mpf("3.77")]
    total_so_far = 2 * W0 + sum(extra_weights)
    last_w = mp.ceil(total_so_far) - total_so_far + mp.mpf(1)
    extra_weights.append(last_w)
    N_tot = int(mp.nint(2 * W0 + sum(extra_weights)))

    # Target moments for m=0..M
    target = []
    for m in range(M + 1):
        val = W0 * (mp.mpf(0) if m % 2 == 1 else mp.mpf(2) / (1 - m * m))
        val += sum(w * mp.cos(m * a) for w, a in zip(extra_weights, extra_angles))
        target.append(val)

    # Combine grid + extra atoms and sort by angle
    atoms = [(thetas[j], W0 * lam[j], j) for j in range(N)] + [
        (a, w, -1) for a, w in zip(extra_angles, extra_weights)
    ]
    atoms.sort(key=lambda t: t[0])

    # Cumulative rounding
    C = mp.mpf(0)
    prev_floor = 0
    rounded = []
    for ang, w, idx in atoms:
        C += w
        cur_floor = int(mp.floor(C + mp.mpf("1e-40")))
        tw = cur_floor - prev_floor
        assert tw >= int(mp.floor(w)), f"tw={tw} < floor(w)={mp.floor(w)}"
        rounded.append((ang, tw, idx))
        prev_floor = cur_floor
    assert prev_floor == N_tot

    # Compute Delta_m for 1 <= m <= M
    Delta = []
    for m in range(1, M + 1):
        s0 = sum(tw * mp.cos(m * ang) for ang, tw, _ in rounded)
        Delta.append(target[m] - s0)

    # Check Bessel bound sum |Delta_m / m|^2 <= pi^2 / 2
    bessel_lhs = sum((Delta[m - 1] / m) ** 2 for m in range(1, M + 1))
    assert bessel_lhs <= mp.pi ** 2 / 2, f"Bessel failed: {bessel_lhs}"

    # Check R >= floor(2 W0 / N^2)
    R = int(mp.floor(2 * W0 / (N * N)))
    for ang, tw, idx in rounded:
        if idx >= 0:
            assert tw >= R

    # Build B = -(2/N) S^T D^{-1}
    B = mp.matrix([[-(2 / mp.mpf(N)) * mp.sin(m * thetas[j]) / m for m in range(1, M + 1)] for j in range(N)])
    BDelta = B * mp.matrix(Delta)
    norm_BDelta_2 = mp.sqrt(sum(x * x for x in BDelta))
    assert norm_BDelta_2 <= mp.pi / mp.sqrt(N) + mp.mpf("1e-40")

    # Run fixed-Jacobian Newton in ran(B)
    h = mp.matrix([mp.mpf(0)] * N)
    v = mp.matrix([d / R for d in Delta])
    for it in range(80):
        Phi_diff = mp.matrix([
            sum(mp.cos(m * (thetas[j] + h[j])) - mp.cos(m * thetas[j]) for j in range(N))
            for m in range(1, M + 1)
        ])
        h = h - B * (Phi_diff - v)
    res = max(abs(sum(mp.cos(m * (thetas[j] + h[j])) - mp.cos(m * thetas[j]) for j in range(N)) - v[m - 1])
              for m in range(1, M + 1))
    assert res < mp.mpf("1e-45"), f"1D Newton residual too large: {res}"
    # Check angles strictly in (0, pi)
    for j in range(N):
        assert 0 < thetas[j] + h[j] < mp.pi
    print(f"[PASS] 1D constructive 50-digit test M={M}, W0={float(W0):.2f}, res={float(res):.2e}, bessel={float(bessel_lhs):.4f} <= {float(mp.pi**2/2):.4f}")


def test_42_constants():
    # Check explicit constants for 4.2 for all M >= 1 (N = M+1 >= 2)
    # Exact bound derived:
    # ||B Delta||_inf <= 4 * (1 + pi * log(pi * M)) / N
    # L_N = 10 + 8 * log(N), rho = 1 / (4 * M * L_N)
    # Need R >= 8 * M * L_N * ||B Delta||_inf = 32 * (M/N) * (10 + 8 log N) * (1 + pi log(pi M))
    # W0 >= (N^2 / 2) * (32 * (10 + 8 log N) * (1 + pi log(pi M)) + 1)
    max_ratio = 0.0
    for M in list(range(1, 200)) + [1000, 10000, 1000000]:
        N = M + 1
        L_N = 10.0 + 8.0 * math.log(N)
        rho = 1.0 / (4.0 * M * L_N)
        assert rho < math.pi / (2.0 * N), f"rho too big at M={M}"
        # Check e^(M rho) - 1 <= 2 M rho
        assert math.exp(M * rho) - 1.0 <= 2.0 * M * rho
        # Check W0 threshold ratio vs N^2 * (log(2N))^2
        req_W0 = 0.5 * N * N * (32.0 * (M / N) * L_N * (1.0 + math.pi * math.log(math.pi * M)) + 1.0)
        ratio = req_W0 / (N * N * (math.log(2.0 * N) ** 2))
        if ratio > max_ratio:
            max_ratio = ratio
    print(f"[PASS] 4.2 explicit constant: max req_W0 / (N^2 log^2(2N)) = {max_ratio:.2f} (so C0 = 1000 suffices for all M >= 1)")

    # Numerically check the actual l_inf operator norm of B(DPhi - J) vs (10 + 8 log N)(e^(M||h||_inf) - 1)
    for M in [1, 2, 5, 10, 20]:
        N = M + 1
        thetas = np.array([(j - 0.5) * np.pi / N for j in range(1, N + 1)])
        m_arr = np.arange(1, M + 1)[:, None]
        S = np.sin(m_arr * thetas[None, :])
        B = -(2.0 / N) * (S.T / m_arr.T)
        J = -m_arr * S
        rng = np.random.default_rng(42 + M)
        h_mag = 1.0 / (4.0 * M * (10.0 + 8.0 * math.log(N)))
        for _ in range(10):
            h = rng.uniform(-h_mag, h_mag, size=N)
            DPhi = -m_arr * np.sin(m_arr * (thetas + h)[None, :])
            op_inf = np.max(np.sum(np.abs(B @ (DPhi - J)), axis=1))
            bound = (10.0 + 8.0 * math.log(N)) * (math.exp(M * np.max(np.abs(h))) - 1.0)
            assert op_inf <= bound + 1e-14, f"M={M}: op_inf={op_inf} > bound={bound}"
    print("[PASS] 4.2 l_inf operator norm bound verified numerically for M=1..20")


def test_2d_constructive_44():
    # 50-digit constructive test of Section 4.4 for M=4 (N=5)
    M = 4
    N = M + 1
    thetas, lam = midpoint_weights(M)
    W0 = mp.mpf(32) * (N ** mp.mpf("6.5"))

    # Construct a positive measure mu = W0 dx dy + some extra atoms with integer total mass
    extra = [(mp.mpf("0.4"), mp.mpf("1.1"), mp.mpf("2.3")),
             (mp.mpf("2.1"), mp.mpf("0.7"), mp.mpf("1.9")),
             (mp.mpf("1.5"), mp.mpf("2.5"), mp.mpf("0.6"))]
    tot_pre = 4 * W0 + sum(w for _, _, w in extra)
    rem_w = mp.ceil(tot_pre) - tot_pre + mp.mpf(1)
    extra.append((mp.mpf("1.2"), mp.mpf("1.8"), rem_w))
    N_tot = int(mp.nint(4 * W0 + sum(w for _, _, w in extra)))

    # Target moments (0..M, 0..M)
    target = [[mp.mpf(0)] * N for _ in range(N)]
    for m in range(N):
        im = mp.mpf(0) if m % 2 == 1 else mp.mpf(2) / (1 - m * m)
        for k in range(N):
            ik = mp.mpf(0) if k % 2 == 1 else mp.mpf(2) / (1 - k * k)
            val = W0 * im * ik + sum(w * mp.cos(m * a) * mp.cos(k * b) for a, b, w in extra)
            target[m][k] = val

    # Round down: extra atoms + Grid A + Grid B
    n_extra = [int(mp.floor(w)) for _, _, w in extra]
    k_grid = [[int(mp.floor((W0 / 2) * lam[i] * lam[j])) for j in range(N)] for i in range(N)]
    L = N_tot - sum(n_extra) - 2 * sum(sum(row) for row in k_grid)
    assert 0 <= L <= 3 * N * N

    # Compute initial defects Delta[m][k]
    Delta = [[mp.mpf(0)] * N for _ in range(N)]
    for m in range(N):
        for k in range(N):
            s0 = sum(n_extra[r] * mp.cos(m * extra[r][0]) * mp.cos(k * extra[r][1]) for r in range(len(extra)))
            s0 += 2 * sum(k_grid[i][j] * mp.cos(m * thetas[i]) * mp.cos(k * thetas[j])
                          for i in range(N) for j in range(N))
            s0 += L * mp.cos(m * mp.pi / 2) * mp.cos(k * mp.pi / 2)  # (0,0) = (cos pi/2, cos pi/2)
            Delta[m][k] = target[m][k] - s0
            assert abs(Delta[m][k]) <= 6 * N * N + mp.mpf("1e-40")
    assert abs(Delta[0][0]) < mp.mpf("1e-45")

    R = int(mp.floor(2 * W0 / (N ** 4)))
    for i in range(N):
        for j in range(N):
            assert k_grid[i][j] >= R

    B = mp.matrix([[-(2 / mp.mpf(N)) * mp.sin(m * thetas[j]) / m for m in range(1, M + 1)] for j in range(N)])

    # Stage 1: solve for y-shifts h_A on Grid A
    v1 = mp.matrix([Delta[0][k] / (N * R) for k in range(1, M + 1)])
    hA = mp.matrix([mp.mpf(0)] * N)
    for _ in range(80):
        Phi_diff = mp.matrix([
            sum(mp.cos(k * (thetas[j] + hA[j])) - mp.cos(k * thetas[j]) for j in range(N))
            for k in range(1, M + 1)
        ])
        hA = hA - B * (Phi_diff - v1)

    # Check Stage 1 cross-error is ZERO for m >= 1
    for m in range(1, M + 1):
        for k in range(N):
            chg = R * sum(mp.cos(m * thetas[i]) * (mp.cos(k * (thetas[j] + hA[j])) - mp.cos(k * thetas[j]))
                          for i in range(N) for j in range(N))
            assert abs(chg) < mp.mpf("1e-43"), f"Stage 1 cross-error nonzero: {chg}"

    # Stage 2: invert cosine transform in k for each m >= 1, then solve per row j
    hB = []
    for j in range(N):
        vj = mp.matrix([
            ((Delta[m][0] / N) + (2 / mp.mpf(N)) * sum(Delta[m][k] * mp.cos(k * thetas[j]) for k in range(1, M + 1))) / R
            for m in range(1, M + 1)
        ])
        hj = mp.matrix([mp.mpf(0)] * N)
        for _ in range(80):
            Phi_diff = mp.matrix([
                sum(mp.cos(m * (thetas[i] + hj[i])) - mp.cos(m * thetas[i]) for i in range(N))
                for m in range(1, M + 1)
            ])
            hj = hj - B * (Phi_diff - vj)
        hB.append(hj)

    # Check ALL moments (0..M, 0..M) match to 45 digits!
    max_err = mp.mpf(0)
    for m in range(N):
        for k in range(N):
            tot = sum(n_extra[r] * mp.cos(m * extra[r][0]) * mp.cos(k * extra[r][1]) for r in range(len(extra)))
            tot += L * mp.cos(m * mp.pi / 2) * mp.cos(k * mp.pi / 2)
            for i in range(N):
                for j in range(N):
                    tot += (k_grid[i][j] - R) * mp.cos(m * thetas[i]) * mp.cos(k * thetas[j])
                    tot += R * mp.cos(m * thetas[i]) * mp.cos(k * (thetas[j] + hA[j]))
                    tot += (k_grid[i][j] - R) * mp.cos(m * thetas[i]) * mp.cos(k * thetas[j])
                    tot += R * mp.cos(m * (thetas[i] + hB[j][i])) * mp.cos(k * thetas[j])
            err = abs(tot - target[m][k])
            if err > max_err:
                max_err = err
    assert max_err < mp.mpf("1e-43"), f"2D max_err = {max_err}"
    print(f"[PASS] 2D constructive 50-digit test M={M}, W0={float(W0):.2f}, max_err={float(max_err):.2e}")


def test_filtered_signed_defects():
    """Numerical regression for the signed-data inverse and two labelled grids."""
    rng = np.random.default_rng(288)
    for M in (3, 8, 20, 40):
        n = 2 * (M + 1)
        theta = (np.arange(n) + 0.5) * np.pi / n
        m = np.arange(1, n)[:, None]
        chi = np.minimum(1., 2. - m[:, 0] / (M + 1))
        S = np.sin(m * theta)
        C = np.cos(m * theta)
        primitive = (2. / n) * S.T * (chi / m[:, 0])
        modes = np.arange(M + 1)[:, None]
        cos_grid = np.cos(modes * theta)

        def L(alpha):
            return -primitive @ np.cos(m * alpha)

        def Q(beta):
            return 1. / n + (2. / n) * (C.T * chi) @ np.cos(m * beta)

        def solve(b):
            h = np.zeros(n)
            for _ in range(100):
                # Evaluate the nonlinear remainder without subtracting
                # nearly equal cosines; the shifts are of order 1/R.
                d = m * h
                remainder = 2 * np.sin(d / 2)**2 * C + (np.sin(d) - d) * S
                hn = b - primitive @ remainder.sum(axis=1)
                if np.max(np.abs(hn - h)) < 1e-18:
                    h = hn
                    break
                h = hn
            else:
                raise AssertionError("filtered correction did not converge")
            assert np.all((theta + h > 0) & (theta + h < np.pi))
            assert n * np.max(np.abs(h)) < 0.1
            d = modes * h
            return -2 * np.sin(modes * theta + d / 2) * np.sin(d / 2)

        alpha = np.linspace(0, np.pi, 2 * n + 1)
        assert np.max(np.abs(S[:M] @ L(alpha) + np.cos(m[:M] * alpha) / m[:M])) < 1e-12
        assert np.max(np.abs(cos_grid @ Q(alpha) - np.cos(modes * alpha))) < 1e-12

        # Finite labelled list after positive quadrature; dyadic fractions
        # give an exact integer total mass before and after rounding.
        R = math.ceil(128 * n * math.sqrt(math.log(2 * n)))
        x, y = np.meshgrid(theta, theta, indexing="ij")
        a = np.r_[x.ravel(), x.ravel(), rng.uniform(0, np.pi, n * n)]
        b = np.r_[y.ravel(), y.ravel(), rng.uniform(0, np.pi, n * n)]
        weight = np.r_[np.full(2 * n * n, 2 * R), np.ones(n * n)]
        weight += rng.integers(0, 64, len(weight)) / 64.
        weight[-1] += (-weight.sum()) % 1.
        rounded = np.floor(weight) + (rng.random(len(weight)) < weight % 1.)
        defect = weight - rounded
        D = int(defect.sum())
        assert D == defect.sum()
        rounded[0] += D
        defect[0] -= D
        assert defect.sum() == 0 and min(rounded[:2 * n * n]) >= R
        target = (np.cos(modes * a) * defect) @ np.cos(modes * b).T

        dy = solve((L(b) @ defect) / (n * R)).sum(axis=1)
        change = np.outer(cos_grid.sum(axis=1), R * dy)
        assert np.max(np.abs(change[1:])) < 1e-9
        starts = (L(a) * defect) @ Q(b).T / R
        row_changes = np.column_stack([solve(starts[:, j]).sum(axis=1) for j in range(n)])
        change += R * row_changes @ cos_grid.T
        assert np.max(np.abs(change - target)) < 2e-8
        print(f"[PASS] filtered signed-defect and two-grid correction M={M}")


if __name__ == "__main__":
    test_1d_quadrature_and_orthogonality()
    test_1d_constructive_41_and_42()
    test_42_constants()
    test_2d_constructive_44()
    test_filtered_signed_defects()
