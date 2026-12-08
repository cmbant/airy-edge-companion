#!/usr/bin/env python3
# log: certify_r513_weak_lp.txt
"""Outward-rounded python-flint (Arb) certificate C.1 of Theorem N.1 (sharp two-level Neumann LP).

Home: a research note (Neumann-shell notes; Theorem C.1, Lemmas C.2-C.3).
Notation (s = a_1' the top Neumann shell, h_{lam,y}(z) = (R_{lam,y} Ai(z+.))(0), t(y) the second node
of the top endpoint branch lam_1(y)) is that of the note.  Certifies, with t_0 = -3.60278:

    t(2.32) > t_0,   t(2.35) < t_0,   t(2.39) > t_0,   q_3(lam_1(y), y) < -3.777  (2.32 <= y <= 2.39),
    t(y) >= -3.649  (2.32 <= y <= 2.39).

Every proof-carrying inequality is a counted `check(...)` that prints PASS/FAIL and fails closed
(non-zero exit code); there is no `assert`, so the result is unchanged under `python -O`.  Helper
functions raise ValueError on an ill-posed enclosure (non-finite ball), never `assert`.

The infinite-operator bounds used here (operator-tail and endpoint error C.5-C.6, Gram and vector tails,
the lam-variation bound C.8, the rank-one Hilbert-Schmidt residual and its integral tails C.11-C.13) are
stated and proved in the note, with the constants coded below:
    rank N = 30 Gaussian separation, operator-tail split R = 10, Gram/vector cut-off 24, rank-one
    cut-off 32, 100-bit Arb balls.
Requires python-flint.
"""

from __future__ import annotations

import sys
import time
from math import factorial

from flint import acb, arb, arb_mat, ctx

ctx.prec = 100
RANK = 30
SPLIT = 10  # operator-tail split R of (C.5)
END = 24  # Gram/vector cut-off of (C.7)
UPPER = 32  # rank-one integral cut-off of (C.11)-(C.13)
S0 = arb("-3.60278")  # t_0
LOWER_TEST = arb("-3.777")
INDEX_TEST = arb("-1.5")
KAPPA = arb("0.031")
SHELL = arb.airy_ai_zero(1, derivative=1)  # s = a_1'
AIRY_1 = arb.airy_ai_zero(1)
AIRY_2 = arb.airy_ai_zero(2)

ok_all = True
n_checks = 0


def check(cond: object, msg: str) -> bool:
    """Counted, fail-closed check (an Arb comparison on an undecided ball is False)."""
    global ok_all, n_checks
    flag = bool(cond)
    ok_all = ok_all and flag
    n_checks += 1
    print(f"  [{'PASS' if flag else 'FAIL'}] {msg}")
    return flag


def gaussian_prefactor(y):
    """C_y = e^{y^3/12} / sqrt(4 pi y)."""
    return (y**3 / 12).exp() / (4 * arb.pi() * y).sqrt()


def integrate(function, upper):
    """Enclose a real integral of an entire integrand on [0, upper]."""
    integral = acb.integral(
        lambda t, analytic: function(t), 0, upper,
        abs_tol=arb("1e-19"), rel_tol=arb("1e-19"),
    )
    if not integral.is_finite():
        raise ValueError("non-finite Arb integral")
    return integral.real


def operator_tail_ratio(y):
    """rho = R^2 / (2 y (N + 1)) of (C.5); must be < 1."""
    return arb(SPLIT) ** 2 / (2 * y * (RANK + 1))


def operator_tail_norm(y):
    """Bound (C.5) on ||T_y - T_{y,N}||."""
    ratio = operator_tail_ratio(y)
    peak = ((y**4 + 8 * RANK * y).sqrt() - y**2) / 2
    first = (
        (2 * arb.pi() * y).sqrt() * peak ** (2 * RANK)
        * (-y * peak - peak**2 / (2 * y)).exp()
        / ((2 * y) ** RANK * factorial(RANK))
    )
    prefactor = gaussian_prefactor(y)
    return prefactor * (first / (1 - ratio) + (-y * SPLIT).exp() / y)


def endpoint_error(y, max_lambda):
    """Bound (C.6) on |h(z) - h_N(z)| for lam <= max_lambda and K_0(z,z) < 1."""
    return max_lambda**2 * gaussian_prefactor(y) * operator_tail_norm(y) / y.sqrt()


def endpoint_values(y, lo, hi, z0):
    """Enclose h_{lo,y}(s), h_{hi,y}(s), and h_{lam,y}(z0) for every lam in [lo, hi]."""
    normalization = [((2 * y) ** n * factorial(n)).sqrt() for n in range(RANK)]
    gram_tail = (-y * END).exp() / y
    vector_tail = gram_tail.sqrt()
    moments = [
        integrate(lambda t: t**n * (-y * t - t**2 / (2 * y)).exp(), END)
        for n in range(2 * RANK - 1)
    ]
    gram = arb_mat([
        [moments[j + k] / (normalization[j] * normalization[k])
         + arb(0, gram_tail) for k in range(RANK)]
        for j in range(RANK)
    ])
    vectors = arb_mat([
        [
            integrate(
                lambda t: t**n / normalization[n]
                * (-y * t / 2 - t**2 / (4 * y)).exp()
                * (t + z).airy_ai(),
                END,
            ) + arb(0, vector_tail)
            for z in (SHELL, z0)
        ]
        for n in range(RANK)
    ])
    identity = arb_mat(RANK, RANK)
    for j in range(RANK):
        identity[j, j] = 1
    prefactor = gaussian_prefactor(y)
    pad = arb(0, endpoint_error(y, hi))

    def correction(lam):
        weight = lam * prefactor
        return weight * (identity + weight * gram).solve(vectors)

    at_lo = SHELL.airy_ai() - correction(lo)[0, 0] + pad
    at_hi = SHELL.airy_ai() - correction(hi)[0, 0] + pad
    mid = (lo + hi) / 2
    # d_lam h(z) = -[T_y R^2 phi_z](0), |.| <= ||T_y(0,.)||_2 ||phi_z|| <= C_y / sqrt(y).
    variation = (hi - lo) / 2 * prefactor / y.sqrt()
    middle = z0.airy_ai() - correction(mid)[0, 1] + pad + arb(0, variation)
    return at_lo, at_hi, middle


def rank_one_hypotheses(y, z):
    """Hypotheses of the tail bounds (C.11)-(C.13): y in [2,3], z in [-4,0], kappa <= 1/20, C_y < 2."""
    return bool(2 <= y <= 3 and -4 <= z <= 0 and KAPPA <= arb("0.05")
                and gaussian_prefactor(y) < 2)


def rank_one_error(y, z):
    """Enclose ||S_z(y) - L||_HS, S_z = T_y' - z T_y, L the orthogonal HS projection on psi (x) psi."""
    if not rank_one_hypotheses(y, z):
        raise ValueError("rank-one tail hypotheses violated")
    prefactor = gaussian_prefactor(y)
    tail = 8 * arb(UPPER) ** 5 * arb(-2 * UPPER).exp() / (2 - arb(5) / UPPER)
    pad = arb(0, tail)
    constant = y**2 / 4 - 1 / (2 * y) - z
    b = 1 / (4 * y**2)
    c = 3 / (8 * y)
    sqrt_c = c.sqrt()
    kappa = KAPPA

    def squared_kernel(x):
        # e^{y x} * int_x^inf (A + b x^2 - p/2)^2 e^{-y p} dp, times e^{-yx - x^2/(2y)}.
        value = constant + b * x**2
        return (
            value**2 / y - value * (x / y + 1 / y**2)
            + (x**2 / y + 2 * x / y**2 + 2 / y**3) / 4
        ) * (-y * x - x**2 / (2 * y)).exp()

    def pairing(p):
        gaussian = (-c * p**2).exp()
        m0 = arb.pi().sqrt() / sqrt_c * (sqrt_c * p).erf()
        m2 = (m0 - 2 * p * gaussian) / (2 * c)
        m4 = (3 * m2 - 2 * p**3 * gaussian) / (2 * c)
        linear = constant - p / 2
        factors = (1 - kappa * p / 2) ** 2
        return (-y * p - p**2 / (8 * y)).exp() * (
            factors * linear * m0
            + (factors * b - kappa**2 * linear / 4) * m2
            - kappa**2 * b / 4 * m4
        )

    norm = integrate(
        lambda t: (-y * t - t**2 / (2 * y)).exp() * (1 - kappa * t) ** 2, UPPER
    ) + pad
    square = prefactor**2 * integrate(squared_kernel, UPPER) + pad
    cross = prefactor / 2 * integrate(pairing, UPPER) + pad
    return (square - (cross / norm) ** 2).sqrt()


def main() -> int:
    t_start = time.time()
    print("=== Certificate C.1 for Theorem N.1 (Neumann-shell notes, a research note) ===")

    print("--- Step 1: ordering and unweighted kernel norms ---")
    check(AIRY_2 < LOWER_TEST < S0,
          "a_2 < -3.777 < t_0 (q_3 < -3.777 puts t_0 above the third node)")
    check(S0 < SHELL and AIRY_1 < INDEX_TEST < SHELL,
          "t_0 < s = a_1' and a_1 < -1.5 < s")
    a2_prime = arb.airy_ai_zero(2, derivative=1)
    check(AIRY_2 < arb("-3.65") and S0 < a2_prime,
          f"a_2 < -3.65 and t_0 < a_2' = {a2_prime.str(6)} (so (-3.65, t_0) lies in (a_2, a_2'), N.1(3))")
    for name, z in (("s", SHELL), ("t_0", S0)):
        norm = z.airy_ai(derivative=1) ** 2 - z * z.airy_ai() ** 2
        check(norm < 1, f"K_0({name},{name}) = Ai'^2 - z Ai^2 = {norm.str(5)} < 1 (so ||phi_z|| < 1)")

    cases = (
        ("2.32", "10.88602", "10.88605", 1),
        ("2.35", "10.45196", "10.45199", -1),
        ("2.39", "9.88984", "9.88987", 1),
    )
    heights = [arb(case[0]) for case in cases]
    ceilings = [arb(case[2]) for case in cases]
    print("--- Step 2: operator-tail hypotheses and lambda-brackets are well posed ---")
    check(heights[0] >= 1 and heights[0] < heights[1] < heights[2],
          "heights 1 <= 2.32 < 2.35 < 2.39 (top branch of Lemma M.5 exists for y >= 1)")
    for (y_text, lo_text, hi_text, _), y in zip(cases, heights):
        check(operator_tail_ratio(y) < 1,
              f"y={y_text}: rho = R^2/(2y(N+1)) = {operator_tail_ratio(y).str(5)} < 1 (C.5)")
        check(arb(lo_text) < arb(hi_text),
              f"y={y_text}: bracket [{lo_text}, {hi_text}] is a nonempty interval")
    check(all(ceiling <= ceilings[0] for ceiling in ceilings[1:]),
          "lam_hi(y) <= lam_hi(2.32) for all three heights (hypothesis of (C.10) at Y = 2.39)")

    print("--- Step 3: second-node index test q_2 < -1.5 < s at the tested crossings (C.9)-(C.10) ---")
    check(rank_one_hypotheses(heights[-1], INDEX_TEST),
          "rank-one tail hypotheses at (y, z) = (2.39, -1.5): y in [2,3], z in [-4,0], kappa <= 1/20, C_y < 2")
    q2_lambda = ceilings[0] * (-INDEX_TEST * (heights[-1] - heights[0])).exp()
    q2_error = q2_lambda * rank_one_error(heights[-1], INDEX_TEST)
    check(q2_error < INDEX_TEST - AIRY_1,
          f"q_2 < -1.5: lam*||S-L||_HS = {q2_error.str(5)} < z - a_1 = {(INDEX_TEST - AIRY_1).str(5)}")

    print("--- Step 4: endpoint brackets h(s) > 0 > h(s) and signs of h(t_0) throughout each bracket ---")
    for y_text, lo_text, hi_text, sign in cases:
        y, lo, hi = map(arb, (y_text, lo_text, hi_text))
        at_lo, at_hi, middle = endpoint_values(y, lo, hi, S0)
        check(at_lo > 0, f"y={y_text}: h_(lam={lo_text})(s) = {at_lo.str(4)} > 0")
        check(at_hi < 0, f"y={y_text}: h_(lam={hi_text})(s) = {at_hi.str(4)} < 0")
        check(sign * middle > 0,
              f"y={y_text}: sign h(t_0) = {'+' if sign > 0 else '-'} on the whole bracket: {middle.str(4)}"
              f" => t(y) {'>' if sign > 0 else '<'} t_0")

    print("--- Step 5: third-node bound q_3 < -3.777 on [2.32, 2.39] by (C.9)-(C.10) at j = 2 ---")
    for left, right, ceiling in zip(heights, heights[1:], ceilings):
        check(rank_one_hypotheses(right, LOWER_TEST),
              f"rank-one tail hypotheses at (y, z) = ({right.str(4)}, -3.777)")
        comparison_lambda = ceiling * (-LOWER_TEST * (right - left)).exp()
        residual = comparison_lambda * rank_one_error(right, LOWER_TEST)
        check(residual < LOWER_TEST - AIRY_2,
              f"y in [{left.str(4)}, {right.str(4)}]: lam*||S-L||_HS = {residual.str(5)}"
              f" < z - a_2 = {(LOWER_TEST - AIRY_2).str(5)} => q_3 < -3.777")

    print("--- Step 6: lower bound t(y) > -3.649 on [2.32, 2.39] (C.3(b) contrapositive, sign pattern C.4) ---")
    z_low = arb("-3.649")
    norm = z_low.airy_ai(derivative=1) ** 2 - z_low * z_low.airy_ai() ** 2
    check(norm < 1, f"K_0(z,z) = {norm.str(5)} < 1 at z=-3.649 (hypothesis of Lemma C.2)")
    check(z_low > LOWER_TEST and z_low < AIRY_1,
          "-3.777 < z = -3.649 < a_1, so q_3 < z < a_1 <= q_1 at every lam >= 0")
    floors = [arb(case[1]) for case in cases]
    for left, right, floor in zip(heights, heights[1:], floors[1:]):
        # Lam e^{z y_L} = lam_lo(y_R) e^{z y_R} < lam_1(y) e^{z y} for y in [y_L, y_R] (lam_1 e^{zy} decreasing).
        low_lambda = floor * (z_low * (right - left)).exp()
        _, _, value = endpoint_values(left, low_lambda, low_lambda, z_low)
        check(value > 0,
              f"y in [{left.str(4)}, {right.str(4)}]: h_(Lam={low_lambda.str(8)}, y={left.str(4)})(-3.649)"
              f" = {value.str(5)} > 0 => q_2(Lam, y_L) > -3.649 => t(y) >= -3.649")

    print("--- Step 7: negative regressions ---")
    wrong_s0 = arb("-3.6035")
    norm = wrong_s0.airy_ai(derivative=1) ** 2 - wrong_s0 * wrong_s0.airy_ai() ** 2
    check(norm < 1, f"K_0(z,z) = {norm.str(5)} < 1 at the regression point z=-3.6035 (hypothesis of Lemma C.2)")
    _, _, middle = endpoint_values(heights[1], arb("10.45196"), arb("10.45199"), wrong_s0)
    check(middle > 0,
          f"regression 1: at y=2.35 the test at z=-3.6035 gives h = {middle.str(4)} > 0, "
          "so 'second node below -3.6035' is correctly NOT certified")
    z_bad = arb("-4")
    bad_residual = ceilings[1] * (-z_bad * (heights[2] - heights[1])).exp() \
        * rank_one_error(heights[2], z_bad)
    check(not bad_residual < z_bad - AIRY_2,
          f"regression 2: rank-one test at z=-4 is correctly NOT satisfied "
          f"(residual {bad_residual.str(5)} >= z - a_2 = {(z_bad - AIRY_2).str(5)})")

    print(f"\nElapsed: {time.time() - t_start:.2f}s")
    if ok_all:
        print(f"ALL {n_checks} CHECKS PASSED. C.1: t(2.32) > t_0 > t(2.35) < t_0 < t(2.39), q_3 < -3.777 and t >= -3.649 on [2.32, 2.39].")
        return 0
    print(f"CERTIFICATION FAILED ({n_checks} checks run).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
