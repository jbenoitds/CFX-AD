"""
Cost to convergence (Table S4): one method on one molecule of Table 3 in a fresh process, so that
each CF run pays its own just-in-time compilation. cc-pVTZ, default grid and guess, 1e-9 Eh, the
SCF ladder of the Table 3 runs for all four methods.

  python -u bench_timing.py <pbe|pbeh|cfx|cfxmix> <molecule>     (molecule names of bench_energies.py)

Appends a row to timing.csv: cycles = SCF cycles; wall_s = whole calculation; compile_s = JAX tracing,
lowering and XLA compilation; first_s = end of the first cycle; it_med_s = median later cycle.
"""
import os, sys, time, statistics, platform

T0 = time.time()
meth, name = sys.argv[1], sys.argv[2]
if meth not in ("pbe", "pbeh", "cfx", "cfxmix"):
    sys.exit("method: pbe | pbeh | cfx | cfxmix")
os.environ["CFLAMBD"] = "0.2" if meth == "cfxmix" else "0.0"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("CFOUT", HERE)
sys.path.insert(0, HERE)
import bench_diagnostics as C   # LAMBD from CFLAMBD

compile_s = [0.0]
if meth.startswith("cf"):
    import jax.monitoring as jm
    def _lis(event, duration, **kw):
        if event.startswith("/jax/core/compile/") and event.endswith("_duration"):
            compile_s[0] += duration
    jm.register_event_duration_secs_listener(_lis)
    C.engine()

L = C.literals("bench_energies.py", ["MOLECULES"])["MOLECULES"]
if name not in L:
    sys.exit(f"unknown molecule {name}")
sp, pos = L[name]
els = C.atoms_of(name)
from pyscf import gto, dft, lib


class Stamp(C.CycleCounter):
    def __init__(self):
        super().__init__(); self.t = []

    def __call__(self, envs):
        super().__call__(envs); self.t.append(time.time())


cnt = Stamp()
t_start = time.time()
mol = gto.M(atom=[[el, tuple(pos[i])] for i, el in enumerate(els)], spin=sp, basis="cc-pVTZ", verbose=0)
if meth.startswith("cf"):
    make = C.cf_mf_factory(mol, sp, 100, 1e-9, 8, "")
else:
    def make():
        m = dft.UKS(mol) if sp > 0 else dft.RKS(mol)
        m.xc = "PBE" if meth == "pbe" else "PBE0"
        m.max_cycle = 100; m.conv_tol = 1e-9; m.diis_space = 8
        return m
mf, how = C.ladder(make, sp, cnt)
wall = time.time() - t_start
first = cnt.t[0] - t_start if cnt.t else float("nan")
gaps = [b - a for a, b in zip(cnt.t, cnt.t[1:])]
it_med = statistics.median(gaps) if gaps else float("nan")
try:
    rss = int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1024
except Exception:
    rss = float("nan")
p = os.path.join(OUT, "timing.csv")
new = not os.path.exists(p)
with open(p, "a") as f:
    if new:
        f.write(f"# timing | {platform.processor() or platform.machine()} | threads {lib.num_threads()}\n"
                "method,molecule,spin,E_tot_Ha,converged,how,cycles,wall_s,compile_s,first_s,"
                "it_med_s,peak_rss_mb,import_s,started\n")
    f.write(f"{meth},{name},{sp},{mf.e_tot:.10f},{bool(mf.converged)},{how},{cnt.n},{wall:.2f},"
            f"{compile_s[0]:.2f},{first:.2f},{it_med:.3f},{rss:.0f},{t_start - T0:.2f},"
            f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
print(f"[{meth}] {name} E={mf.e_tot:.8f} conv={mf.converged} how={how} cycles={cnt.n} "
      f"wall={wall:.1f}s compile={compile_s[0]:.1f}s first={first:.1f}s it_med={it_med:.2f}s", flush=True)
