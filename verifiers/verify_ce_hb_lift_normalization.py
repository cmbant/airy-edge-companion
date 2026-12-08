"""Check the seed mass and the origin identities of the common CE lift."""

from sympy import simplify, symbols

delta, mass, a, cardinal_mass, floor_mass, k = symbols(
    "delta mass a cardinal_mass floor_mass k", positive=True
)
w_q0, w_g1, w_s, w_f = symbols("w_q0 w_g1 w_s w_f")

terminal_coefficient = (a * floor_mass + mass / delta) / cardinal_mass
physical_seed_mass = delta * (a * floor_mass - terminal_coefficient * cardinal_mass)
assert simplify(physical_seed_mass + mass) == 0
assert simplify((physical_seed_mass + mass) / 2) == 0

eta = w_q0 / (k - w_g1)
assert simplify(w_q0 + eta * w_g1 - k * eta) == 0

# Evaluate the two edges at zero and at the reflected origin argument.
physical_w_at_reflection = w_f + 2 * eta * w_g1
physical_mass = physical_seed_mass + 2 * eta
fourier_origin = w_s - k * physical_mass
physical_origin = -physical_w_at_reflection + k * mass
assert simplify((fourier_origin - physical_origin).subs(w_q0, (w_f + w_s) / 2)) == 0

print("exact seed mass, odd-origin cancellation, and equality of CE origin values")
