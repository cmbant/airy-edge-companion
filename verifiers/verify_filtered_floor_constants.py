"""Exact rational margins in the explicit filtered midpoint-cosine inverse."""
from fractions import Fraction as F

# Use pi < 22/7 and 1/sqrt(3) < 3/5 in the derivative estimate.
assert F(3, 5)**2 > F(1, 3)
assert (5*F(3, 5) + 3*F(22, 7))/2 < 7
assert F(7, 16) < F(1, 2)
assert 640//2 >= 96*F(22, 7)
print("Filtered inverse: derivative bound 7n, contraction radius 1/(16n), floor 640 N^2: exact margins PASS")
