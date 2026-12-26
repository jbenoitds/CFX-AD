"""
The BH76 open-shell species whose SCF needs explicit occupation control:
  CFX    (lambda = 0.0): RKT04 RKT07 RKT09 RKT10 RKT17 RKT19 ch3fclts
  CFXmix (lambda = 0.2): RKT04 RKT07 RKT10 RKT17

The strategies of bench_barriers.py are not reliable for them (no convergence, or very slow).
Here the SCF starts from the occupied orbitals of the converged solution, shipped in
data/bh76_start_orbitals.npz, and the occupation follows them with the maximum overlap method (MOM):
a level-shifted DIIS run, then an unshifted one. The run therefore checks that the solution used in
the paper is stationary and recomputes its energy; it is not a search for the lowest state.

Rows are appended to the CSV of bench_barriers.py (same format), so `bench_barriers.py --all`
skips these species and `--report` includes them. run_bh76.sh calls this script first.

Usage (CFLAMBD = 0.0 or 0.2; cc-pVTZ, default grid):
  python -u bench_barriers_mom.py --list     # species still to run at this lambda
  python -u bench_barriers_mom.py <NAME>     # one species per process
CFMAXMEM and CFCHUNK as in bench_barriers.py.
"""
import sys, os, time, types
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np
import bh76_lib as B

LAMBD  = float(os.environ.get("CFLAMBD", "0.0"))
MAXMEM = float(os.environ.get("CFMAXMEM", "2200"))
BASIS  = "cc-pVTZ"                                  # basis of the stored orbitals
OUT    = f"{ROOT}/barriers_ccpvtz_cf_lambd{LAMBD}.csv"
START  = np.load(f"{ROOT}/data/bh76_start_orbitals.npz")
_key   = lambda name, spin: f"{name}_lambd{LAMBD}_{spin}"
NAMES  = [n for n in ("RKT10", "RKT17", "RKT07", "RKT04", "ch3fclts", "RKT19", "RKT09")
          if _key(n, "alpha") in START.files]       # quickest first

# (level shift, damping, DIIS, max cycles). FALLBACK is used only if nothing in STAGES converged.
STAGES = [(0.2, 0.0, True, 100), (0.0, 0.0, True, 40)]
if LAMBD == 0.0:
    STAGES_BY_NAME = {"RKT17": [(0.5, 0.5, False, 60)]}
else:
    STAGES_BY_NAME = {}
FALLBACK = [(0.5, 0.5, False, 60), (0.5, 0.0, True, 150)]


def done():
    if not os.path.exists(OUT):
        return set()
    return {ln.split(",")[0] for ln in open(OUT) if "," in ln and not ln.startswith(("#", "species"))}


args = sys.argv[1:]
if args == ["--list"]:
    print("\n".join(n for n in NAMES if n not in done())); sys.exit(0)
if len(args) != 1 or args[0] not in NAMES:
    sys.exit(f"usage: bench_barriers_mom.py --list | <NAME>; at lambda={LAMBD}: {' '.join(NAMES) or 'none'}")
NAME = args[0]
if NAME in done():
    print(f"[{NAME}] already done; skip"); sys.exit(0)

from jax import config
config.update("jax_enable_x64", True)
import CFXm_jax
CFXm_jax.LAMBD = LAMBD                              # must be set before the first traced call
if os.environ.get("CFCHUNK"):
    CFXm_jax.CHUNK = int(os.environ["CFCHUNK"])
from get_veff import U_get_veff
from pyscf.dft import UKS
from pyscf.scf import addons

t0 = time.time()
mol = B.build_mol(NAME, BASIS, verbose=3, species=B.load_species())
nao = mol.nao_nr()
S = mol.intor_symmetric("int1e_ovlp")

# reference orbitals of the MOM, padded to (nao, nao): only the occupied columns are used
ref, occ = np.zeros((2, nao, nao)), np.zeros((2, nao))
for s, spin in enumerate(("alpha", "beta")):
    c = START[_key(NAME, spin)]
    if c.shape != (nao, mol.nelec[s]) or abs(c.T @ S @ c - np.eye(c.shape[1])).max() > 1e-8:
        sys.exit(f"[{NAME}] stored orbitals do not match this molecule and basis")
    ref[s, :, :c.shape[1]] = c; occ[s, :c.shape[1]] = 1.0
dm = np.array([ref[s] @ np.diag(occ[s]) @ ref[s].T for s in (0, 1)])


def run(dm, shift, damp, diis, cycles):
    """One SCF; returns (converged, energy, density). Converged also requires |FDS - SDF| < 2e-4."""
    mf = UKS(mol); mf.get_veff = types.MethodType(U_get_veff, mf)
    mf.conv_tol = 1e-9; mf.max_memory = MAXMEM; mf.diis_space = 8; mf.conv_check = False
    addons.mom_occ_(mf, ref, occ)
    mf.level_shift = shift; mf.damp = damp; mf.max_cycle = cycles
    if not diis:
        mf.diis = False; mf.diis_start_cycle = 10**6
    mf.kernel(dm)
    d = np.asarray(mf.make_rdm1()); f = mf.get_fock(dm=d)
    res = max(np.linalg.norm(f[s] @ d[s] @ S - S @ d[s] @ f[s]) for s in (0, 1))
    print(f"[{NAME}] shift={shift} damp={damp} diis={diis}: E={mf.e_tot:.10f} "
          f"conv={mf.converged} |FDS-SDF|={res:.1e} {time.time()-t0:.0f}s", flush=True)
    return bool(mf.converged) and res < 2e-4, float(mf.e_tot), d


best = None
for stage in STAGES_BY_NAME.get(NAME, STAGES):
    ok, e, dm = run(dm, *stage)
    if ok:
        best = (e, stage[0], dm)
if best is None:
    for stage in FALLBACK:
        ok, e, dm = run(dm, *stage)
        if ok:
            best = (e, stage[0], dm); break
if best is None:
    sys.exit(f"[{NAME}] NOT CONVERGED; no row written")

e, shift, dm = best
(na, nb), (da, db) = mol.nelec, dm
s2 = (na - nb) / 2 * ((na - nb) / 2 + 1) + nb - np.einsum("ij,ji->", da @ S, db @ S)
if not os.path.exists(OUT):                         # same header as bench_barriers.py
    with open(OUT, "a") as f:
        name = {0.0: "CFX", 0.2: "CFXmix"}.get(LAMBD, f"lambda={LAMBD}")
        f.write(f"# BH76 barrier heights | basis={BASIS} | method=cf ({name}) | grid=default(3) | "
                f"geometries=GMTKN55 (Bohr) | E in Hartree | {B.HARTREE2KCAL} kcal/mol per Ha\n")
        f.write("species,charge,mult,natom,nbas,E_tot_Ha,converged,how,secs\n")
with open(OUT, "a") as f:
    f.write(f"{NAME},{mol.charge},{mol.spin + 1},{mol.natm},{nao},{e:.10f},True,mom+shift{shift},"
            f"{time.time() - t0:.1f}\n")
print(f"[{NAME}] E={e:.10f} <S2>={s2:.6f} {time.time()-t0:.0f}s", flush=True)
