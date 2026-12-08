"""Exact checks of the factored Laplace operator and its sign conventions.

The paper proves the zero bound via weighted Rolle. These calculations
check the conjugation and the sign of the forcing polynomial.
"""

from sympy import Function, diff, exp, expand, prod, symbols


def check_factors(m: int) -> None:
    u, y = symbols("u y", real=True)
    nodes = symbols(f"t0:{m}", real=True)
    profile = Function("F")(y)
    forcing = exp(y * u)
    for node in nodes:
        direct = diff(profile, y) - node * profile
        weighted = exp(y * node) * diff(exp(-y * node) * profile, y)
        assert expand(weighted - direct) == 0
        forcing = expand(diff(forcing, y) - node * forcing)

    # Multiplying by -G_N cancels these factors with the sign below.
    assert expand(-forcing / exp(y * u) - (-1) ** (m + 1) * prod(
        node - u for node in nodes
    )) == 0


if __name__ == "__main__":
    for levels in range(1, 6):
        check_factors(levels)
        print(f"m={levels}: exact weighted derivative and forcing sign passed")
