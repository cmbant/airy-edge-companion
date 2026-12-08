"""Check for the remark after Lemma E in the retired note a research note (see paper/blowup_limit.tex, Lemma T4): V(t) >= c_V K_a(t) for x >= x0 = 0.05 (t = c'x^2/3), all c' >= 39.
# log: verify_weight_ratio.txt
V/K_a -> (1-e^{-4 pi x})^2; numerical evidence on a grid (proof sketch via Hankel expansion in the note)."""
import numpy as np
from scipy.special import ive
def ratio(cp, x):
    a = cp/12; t = cp*x*x/3; z = lambda al: 4*np.pi*np.sqrt(al*t); za = z(a)
    k = lambda al: ive(0, z(al))*np.exp(z(al)-za)
    return (k(a)-2*k(a-1)+k(a-2))/k(a)
X = np.concatenate([np.linspace(0.05, 1, 400), np.linspace(1, 20, 200)])
worst = 1
for cp in [39, 50, 100, 200, 400, 1000, 4000, 20000, 1e5]:
    r = min(ratio(cp, x) for x in X); worst = min(worst, r)
    print(f"c'={cp:>8}: min_x>=0.05 V/K_a = {r:.5f}")
print(f"c_V := {worst:.5f} (limit at x0: {(1-np.exp(-4*np.pi*0.05))**2:.5f})")
print("ALL CHECKS PASS" if worst > 0.15 else "CHECK FAILED"); raise SystemExit(0 if worst > 0.15 else 1)
