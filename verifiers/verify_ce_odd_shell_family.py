"""Exact coefficient checks for the odd-shell degeneration in Paper I.

The proof uses Airy bounds for convergence and a positive right tail for
the Laplace sign. The finite checks here concern only the polynomial algebra.
"""

from sympy import I, Poly, expand, prod, symbols


def check_family(ell: int) -> None:
    u, eta = symbols("u eta", real=True)
    # Distinct ordered substitutes for the Airy nodes and the positive center.
    nodes = tuple(-k for k in range(1, ell + 2))
    center = 2
    retained_nodes = nodes[1:-1]
    centers = (center, *retained_nodes)
    boundary = prod(u - b for b in centers)
    q, p = expand(I * prod(u - b + I * eta for b in centers)).as_real_imag()

    assert Poly(p, u).degree() == ell
    assert Poly(q, u).degree() == ell - 1
    assert Poly(q, u).LC() == -ell * eta
    assert expand(p.subs(eta, 0) - boundary) == 0
    assert q.subs(eta, 0) == 0
    for b in centers:
        assert expand((q + I * p).subs(u, b - I * eta)) == 0

    residual = (nodes[0] - u) * (nodes[-1] - u)
    terminal_product = (center - u) * residual * prod(
        (a - u) ** 2 for a in retained_nodes
    )
    assert Poly(terminal_product, u).degree() == 2 * ell + 1
    # Clear denominators in the limiting quotient after stripping Ai(u)^2.
    assert expand(residual * boundary**2 - (center - u) * terminal_product) == 0


if __name__ == "__main__":
    for degree in range(1, 6):
        check_family(degree)
        print(f"m={2 * degree + 1}: exact root shift and two-node cancellation passed")
