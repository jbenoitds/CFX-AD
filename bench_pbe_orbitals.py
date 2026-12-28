"""
Atomization energies on converged PBE orbitals (Table S6), cc-pVTZ, settings of Tables 2 and 3.

  python bench_pbe_orbitals.py pbe [NAME ...]    PBE SCF (saves the density matrices), then PBEh on
                                                 the PBE density matrix and self-consistently
  CFLAMBD=0.0 python bench_pbe_orbitals.py cf [NAME ...]    CFX    energy on the saved PBE densities
  CFLAMBD=0.2 python bench_pbe_orbitals.py cf [NAME ...]    CFXmix energy on the saved PBE densities

Run 'pbe' first. Without NAME, all systems of Table 3 and the atoms they contain. Output in
./pbe_orbitals (CFOUT); resumable. The self-consistent CF energies come from bench_energies.py.
"""
import ast, os, re, sys, time, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.environ.get("CFOUT", os.path.join(HERE, "pbe_orbitals")); os.makedirs(OUT, exist_ok=True)
if len(sys.argv) < 2 or sys.argv[1] not in ("pbe", "cf"):
    print(__doc__); sys.exit(0)
mode, names = sys.argv[1], sys.argv[2:]; LAM = float(os.environ.get("CFLAMBD", "0.0"))
if mode == "cf":
    from jax import config
    config.update("jax_enable_x64", True)
    import CFXm_jax
    CFXm_jax.LAMBD = LAM                           # before the first traced call
    import get_veff as gv
    from get_veff import U_get_veff, R_get_veff
    _call = gv.U_energy_and_grad

    def _padded(*args):
        """Zero-density points up to a multiple of the batch size: one compilation serves every
        system. These points return exactly zero and are cut off."""
        n = len(args[0]); m = -n % CFXm_jax.CHUNK
        e, g = _call(*[np.concatenate([np.asarray(a), np.zeros(m)]) for a in args])
        assert not np.any(e[n:])
        return e[:n], tuple(x[:n].copy() for x in g)
    gv.U_energy_and_grad = _padded
from pyscf import gto
from pyscf.dft import UKS, RKS

L = {n.targets[0].id: ast.literal_eval(n.value)
     for n in ast.parse(open(os.path.join(HERE, "bench_energies.py"), encoding="utf-8").read()).body
     if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("ATOMS", "MOLECULES")}
elements = lambda m: [e for e, c in re.findall(r"([A-Z][a-z]*)(\d*)", m) for _ in range(int(c or 1))]
NEEDED = {e for m in L["MOLECULES"] for e in elements(m)}
ALL = [(a, s, a) for a, s in L["ATOMS"].items() if a in NEEDED]
ALL += [(m, s, [[e, tuple(x)] for e, x in zip(elements(m), pos)]) for m, (s, pos) in L["MOLECULES"].items()]


def make(mol, spin, xc):
    mf = UKS(mol) if spin else RKS(mol)
    mf.xc = xc; mf.max_cycle = 100; mf.conv_tol = 1e-9; mf.diis_space = 8
    return mf


def scf(mol, spin, xc):
    if spin:
        mf = make(mol, spin, xc).newton(); mf.max_cycle = 100; mf.kernel()
        if mf.converged:
            return mf
    mf = make(mol, spin, xc); mf.kernel()
    if not mf.converged:
        dm = mf.make_rdm1(); mf.level_shift = 0.2; mf.damp = 0.4; mf.kernel(dm)
        dm = mf.make_rdm1(); mf.level_shift = 0.0; mf.damp = 0.0; mf.kernel(dm)
    return mf


path = os.path.join(OUT, "pbe_pbeh.csv" if mode == "pbe" else f"cf_lambda{LAM:.2f}.csv")
done = {l.split(",")[0] for l in open(path)} if os.path.exists(path) else set()
if not done:
    open(path, "w").write("system,spin,E_PBE,E_PBEh_on_PBE,E_PBEh,converged\n" if mode == "pbe"
                          else "system,spin,E_CF_on_PBE\n")
for name, spin, spec in ALL:
    if name in done or (names and name not in names):
        continue
    mol = gto.M(atom=spec, spin=spin, basis="cc-pVTZ", verbose=0)
    dmfile = os.path.join(OUT, f"dm_{name}.npy")
    if mode == "pbe":
        p = scf(mol, spin, "PBE"); dm = np.asarray(p.make_rdm1()); np.save(dmfile, dm)
        h = scf(mol, spin, "PBE0")
        vals, tail = [p.e_tot, make(mol, spin, "PBE0").energy_tot(dm=dm), h.e_tot], f",{p.converged and h.converged}"
    else:
        mf = make(mol, spin, "PBE")
        mf.get_veff = types.MethodType(U_get_veff if spin else R_get_veff, mf)
        vals, tail = [mf.energy_tot(dm=np.load(dmfile))], ""
    row = f"{name},{spin}," + ",".join(f"{float(v):.10f}" for v in vals) + tail
    open(path, "a").write(row + "\n"); print(row, flush=True)
