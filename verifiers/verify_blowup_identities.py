"""Exact identities behind the normalization of Proposition T (modular_bootstrap/paper/blowup_limit.tex), on a finite-order functional.
# log: verify_blowup_identities.txt
g = a_1 psi_1 + a_3 psi_3 + a_5 psi_5, psi_k(t) = L_k(4 pi t) e^(-2 pi t) (an element of Abar, hat g = -g), c' = 39.
Hexagon 2611.00174v1: V = K_a - 2K_{a-1} + K_{a-2}, K_alpha(t) = I_0(4 pi sqrt(alpha t)), M = int |g| V dt,
g_vac = g(-a) - 2 g(-a+1) + g(-a+2) = -2 pi int g V dt (eq:2-gvac-cardy).
Phi_c(zeta) := eps (2c'b/3) V(t(b)) G(b) / M, b = xi_* + eps zeta, t(b) = c' b^2/3, eps = c'^(-2/3).
 (1) g_vac = -2 pi int g V dt  (second difference of the entire function g against the Cardy integral).
 (2) eigen-identity at complex alpha: g(-alpha) = -2 pi int g K_alpha dt, alpha = -c' b^2/3, b in the open strip (Lemma A.1).
 (3) int |Phi_c| d zeta over the window b > 0 equals 1 exactly (Jacobian dt = (2c'b/3) eps d zeta).
 (4) int Phi_c d zeta = -g_vac / (2 pi M) exactly.
 (5) Phi_c is real on the real axis and sign Phi_c = sign g there (V > 0 for t > 0)."""
import mpmath as mp
mp.mp.dps = 40
ok = True
def check(name, cond, info=""):
    global ok
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {info}"); ok &= bool(cond)
cp = mp.mpf(39); a = cp/12; eps = cp**(-mp.mpf(2)/3); xs = mp.asinh(1)/mp.pi
coef = {1: mp.mpf(1), 3: mp.mpf('-0.7'), 5: mp.mpf('0.31')}
g = lambda t: sum(c*mp.laguerre(k, 0, 4*mp.pi*t) for k, c in coef.items())*mp.exp(-2*mp.pi*t)
Kal = lambda al, t: mp.besseli(0, 4*mp.pi*mp.sqrt(al*t))
V = lambda t: Kal(a, t)-2*Kal(a-1, t)+Kal(a-2, t)
T = mp.mpf(80); brk = [0, 0.2, 1, 3, 6, 12, 25, 50, T]
M = mp.quad(lambda t: abs(g(t))*V(t), brk)
gv = g(-a)-2*g(-a+1)+g(-a+2)
IgV = mp.quad(lambda t: g(t)*V(t), brk)
print(f"c' = 39, M = {mp.nstr(M, 12)}, g_vac = {mp.nstr(gv, 12)}, int gV = {mp.nstr(IgV, 12)}")
check("(1) g_vac = -2 pi int g V dt", abs(gv+2*mp.pi*IgV) < 1e-18*max(1, abs(gv)), f"(diff {mp.nstr(abs(gv+2*mp.pi*IgV), 3)})")
for b in (mp.mpc('0.3', '0.2'), mp.mpc('0.05', '0.45'), mp.mpc('0.9', '-0.3')):
    al = -cp*b*b/3
    lhs = g(cp*b*b/3); rhs = -2*mp.pi*mp.quad(lambda t: g(t)*Kal(al, t), brk)
    check(f"(2) eigen-identity at b = {mp.nstr(b, 3)}", abs(lhs-rhs) < 1e-15*max(1, abs(lhs)), f"(|diff| {mp.nstr(abs(lhs-rhs), 3)})")
tb = lambda b: cp*b*b/3
Phi = lambda z: eps*(2*cp*(xs+eps*z)/3)*V(tb(xs+eps*z))*g(tb(xs+eps*z))/M
zmax = (mp.sqrt(3*T/cp)-xs)/eps
zb_ = [-xs/eps]+[(mp.sqrt(3*t/cp)-xs)/eps for t in brk[1:]]
nrm = mp.quad(lambda z: abs(Phi(z)), zb_); itg = mp.quad(Phi, zb_)
check("(3) int |Phi_c| = 1 over b > 0 (quadrature error at the zeros of g)", abs(nrm-1) < 1e-8, f"({mp.nstr(nrm, 15)})")
check("(4) int Phi_c = -g_vac/(2 pi M)", abs(itg+gv/(2*mp.pi*M)) < 1e-15, f"({mp.nstr(itg, 12)} vs {mp.nstr(-gv/(2*mp.pi*M), 12)})")
sg = all((mp.sign(Phi(z)) == mp.sign(g(tb(xs+eps*z)))) and abs(mp.im(Phi(z))) == 0 for z in (-3, -1, 0.5, 2, 7))
check("(5) Phi_c real with sign of g on the real axis", sg)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
