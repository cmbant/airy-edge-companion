"""Lemma FCT.4(2) of constant_terms_five.tex: the general holomorphic binomial cutoff.

phi_{p,q}(z;a) = sum_{l=p}^{n} C(n,l) x^l (1-x)^(n-l), n = p+q-1, x = z/(z+a), with phi_{8,8} = phi_kill.
Checks, exactly with sympy, for all p, q = 1..9:
  * d/dz phi_{p,q} = p C(p+q-1,p) a^q z^(p-1) / (z+a)^(p+q);
  * the residue at z = -a of phi_{p,q}/z^(2j) (1 <= j, 2j <= p) and of z^(2k)(1-phi_{p,q}) (0 <= k, 2k <= q-2)
    vanishes; with the decay O(|z|^-2) at infinity and holomorphy on the closed right half-plane this gives
    int_0^inf Re phi_{p,q}(it) t^(-2j) dt = 0 and int_0^inf t^(2k) (1 - Re phi_{p,q}(it)) dt = 0.
"""
import time
import sympy as sp

t0 = time.time()
z = sp.Symbol("z")
a = sp.Symbol("a", positive=True)
fails = 0


def check(name, ok, info=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (" " + info if info else ""))
    fails += 0 if ok else 1


gen_ok, gen_count = True, 0
for p_o in range(1, 10):
    for q_o in range(1, 10):
        n_o = p_o + q_o - 1
        x_o = z / (z + a)
        phi_pq = sum(sp.binomial(n_o, l) * x_o**l * (1 - x_o) ** (n_o - l) for l in range(p_o, n_o + 1))
        d_claim = p_o * sp.binomial(n_o, p_o) * a**q_o * z ** (p_o - 1) / (z + a) ** (p_o + q_o)
        gen_ok &= sp.simplify(sp.diff(phi_pq, z) - d_claim) == 0
        for j in range(1, p_o // 2 + 1):
            gen_ok &= sp.simplify(sp.residue(sp.together(phi_pq / z ** (2 * j)), z, -a)) == 0
            gen_count += 1
        for k_mom in range(0, (q_o - 2) // 2 + 1) if q_o >= 2 else []:
            gen_ok &= sp.simplify(sp.residue(sp.together(z ** (2 * k_mom) * (1 - phi_pq)), z, -a)) == 0
            gen_count += 1
check("exact: general phi_{p,q}, p,q=1..9: derivative p*C(p+q-1,p)*a^q*z^(p-1)/(z+a)^(p+q) "
      "and all admissible Cauchy-moment residues at -a vanish", gen_ok, f"{gen_count} residues")

if fails:
    raise SystemExit(f"{fails} checks FAILED")
print(f"ALL CHECKS PASSED in {time.time() - t0:.2f}s")
