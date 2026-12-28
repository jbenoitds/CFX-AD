"""
Automatic derivatives of the CF energy density against centered finite differences.

  python check_derivatives.py <lambda>        writes derivatives_lambd<lambda>.csv

Converged cc-pVTZ densities of B and H2O, default grid; 5 + 400 points with rho > 1e-8. Each of the 14
inputs x is displaced by h = s*|x| ("relative") or h = s*max(|x|, 1e-4) ("floor").
absolute = |AD - FD|;  relative = |AD - FD| / max(|AD|, |FD|, 1e-8)
"""
import os, sys, types, ast, csv
import numpy as np
ENG = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ENG)
from jax import config, jit, vmap
config.update("jax_enable_x64", True)
import CFXm_jax as C
LAM = float(sys.argv[1]); C.LAMBD = LAM
import get_veff as gv
from pyscf import gto
from pyscf.dft import UKS, RKS
engine = gv.U_energy_and_grad; last = {}
def spy(*a):
    n = len(a[0]); m = -n % C.CHUNK
    a = [np.asarray(x) for x in a]; last["args"] = a
    e, g = engine(*[np.concatenate([x, np.zeros(m)]) for x in a])
    return e[:n], tuple(x[:n].copy() for x in g)
gv.U_energy_and_grad = spy
energy = jit(vmap(C.get_exc_CF))
names = ["rho_u","GA","lap_u","tau_u","rho_d","GB","lap_d","tau_d","GC","epsxu","epsxd","epsxc","exxa","exxb"]
tree = ast.parse(open(f"{ENG}/bench_energies.py").read())
MOL = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MOLECULES")
rows = []
for name, spin, spec in [("B", 1, "B"), ("OHH", 0, [[e, tuple(p)] for e, p in zip("OHH", MOL["OHH"][1])])]:
    mol = gto.M(atom=spec, spin=spin, basis="cc-pVTZ", verbose=0)
    def new():
        mf = (UKS if spin else RKS)(mol); mf.conv_tol = 1e-9; mf.max_cycle = 100
        mf.get_veff = types.MethodType(gv.U_get_veff if spin else gv.R_get_veff, mf); return mf
    mf = new().newton() if spin else new(); mf.max_cycle = 100
    guess = (UKS if spin else RKS)(mol); guess.xc = "pbe"; guess.kernel()
    mf.kernel(guess.make_rdm1()); assert mf.converged
    f = new(); f.get_veff(mol, mf.make_rdm1()); A = last["args"]
    rho = A[0] + A[4]; order = np.argsort(rho)
    orig = [order[int(q*(len(order)-1))] for q in (0.60, 0.80, 0.92, 0.985, 0.999)]      # five points at fixed quantiles of rho
    ok = order[rho[order] > 1e-8]; many = ok[np.linspace(0, len(ok)-1, 400).astype(int)]
    P = np.array(list(orig) + list(many)); X = np.array([a[P] for a in A])               # 14 x npts
    _, g = engine(*X); AD = np.array(g)
    print(f"[{name}] lambda={LAM} E={mf.e_tot:.8f} points={len(P)} finite={np.isfinite(AD).all()}", flush=True)
    for kind, s in [("floor", 1e-6)] + [("relative", t) for t in (1e-3, 1e-4, 1e-5, 1e-6)]:
        FD = np.empty_like(X)
        for k in range(14):
            h = s*(np.maximum(abs(X[k]), 1e-4) if kind == "floor" else abs(X[k])); p = X.copy(); m = X.copy(); p[k] += h; m[k] -= h
            FD[k] = (np.asarray(energy(*p)) - np.asarray(energy(*m)))/(2*h)
        ab = abs(AD-FD); rel = ab/np.maximum(np.maximum(abs(AD), abs(FD)), 1e-8)
        w = rel.max(0); r5 = w[:5]; rn = w[5:]
        print(f"  {kind} s={s:.0e} five points rel:", " ".join(f"{x:.1e}(rho={rho[p]:.1e})" for x, p in zip(r5, P[:5])),
              "| abs max", f"{ab[:, :5].max():.1e}")
        q = np.percentile(rn, [50, 90, 99]); j = int(rn.argmax())
        print(f"         400 points, worst of 14: median {q[0]:.1e} p90 {q[1]:.1e} p99 {q[2]:.1e} max {rn[j]:.1e} at rho={rho[many[j]]:.1e} "
              f"({names[int(rel[:, 5+j].argmax())]}); n>1e-3: {(rn>1e-3).sum()}; n>1e-2: {(rn>1e-2).sum()}", flush=True)
        rows += [[name, LAM, kind, s, int(p), rho[p], names[k], AD[k, i], FD[k, i], ab[k, i], rel[k, i]] for i, p in enumerate(P) for k in range(14)]
with open(f"{ENG}/derivatives_lambd{LAM}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow("system lambda step s point rho ingredient AD FD absolute relative".split()); w.writerows(rows)
print("done, lambda =", LAM)
