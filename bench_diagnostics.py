"""
Diagnostics on the converged CF solutions: <S^2>, SCF cycles and the normalization of the model
exchange hole (Table 5 and Tables S1-S3 of the paper). The engine is imported, not modified; the
systems are read from the other drivers and the SCF ladders are the same.

  energies  [NAME ...]          18 atoms + 19 molecules of Tables 2/3 (cc-pVTZ) at CFLAMBD
  diatomics [--all | NAME ...]  the diatomics of the density/dipole set (aug-cc-pVTZ); open shells
                                only unless --all
  bh76-s2   [--list | --all | NAME ...]
                                open-shell BH76 species; runs bench_barriers.py with CFSAVEDM and
                                computes <S^2> from the saved density (hours for the largest)
  --budget H  stop starting new systems after H hours; every subcommand is resumable

Environment: CFLAMBD (default 0.0 = CFX), CFGRID (grid level for 'energies'), CFOUT (output folder,
default ./diagnostics). The lambda scan of Table 5:
  for L in 0.0 0.05 0.1 0.15 0.2 0.25 0.3; do CFLAMBD=$L python -u bench_diagnostics.py energies; done

Columns: normdev = density-weighted mean |N+1|, norm_signed = the same for |N|-1, so that the signed
deviation <N+1> of Table 5 is -norm_signed (N = integral of the model exchange hole, -1 if normalized).
"""
import ast, os, sys, time, types, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = HERE
sys.path.insert(0, ENGINE)

OUTDIR = os.path.abspath(os.environ.get("CFOUT", os.path.join(HERE, "diagnostics")))
os.makedirs(OUTDIR, exist_ok=True)
LAMBD = float(os.environ.get("CFLAMBD", "0.0"))
LTAG = f"{LAMBD:.2f}"
GRID = os.environ.get("CFGRID", "")
HARTREE2KCAL = 627.5


# ------------------------------------------------------------------ systems, from the drivers
def literals(fname, names):
    """Module-level literal assignments of a driver, without executing it."""
    tree = ast.parse(open(os.path.join(ENGINE, fname), encoding="utf-8").read())
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(out)
    if missing:
        sys.exit(f"[bench_diagnostics] {sorted(missing)} not found in {fname}")
    return out


def atoms_of(name):
    """'CCHHHH' -> ['C','C','H','H','H','H'];  'C2H4'-style names are also accepted."""
    out = []
    for el, n in re.findall(r"([A-Z][a-z]*)(\d*)", name):
        out.extend([el] * (int(n) if n else 1))
    return out


# ------------------------------------------------------------------ engine
_ENG = {}


def engine():
    """Import the engine once, with lambda set before the first traced call."""
    if not _ENG:
        from jax import config
        config.update("jax_enable_x64", True)
        import CFXm_jax
        CFXm_jax.LAMBD = LAMBD
        if not getattr(CFXm_jax, "EXACT_B03", False):
            sys.exit("[bench_diagnostics] this engine copy does not use the exact B03 inversion; "
                     "the paper's results do..")
        from get_veff import U_get_veff, R_get_veff
        import hfx_density
        _ENG.update(CF=CFXm_jax, U=U_get_veff, R=R_get_veff, hfx=hfx_density)
    return _ENG


class CycleCounter:
    """SCF callback: counts every SCF cycle (DIIS or second-order macro-iteration) of a ladder."""
    def __init__(self):
        self.n = 0

    def __call__(self, envs):
        self.n += 1


def ladder(make_mf, spin, cnt):
    """The ladder of the other drivers (bench_energies.run_system / bench_dipoles.run_cf): open shells try
    SOSCF first, then DIIS, then level shift + damping followed by an unshifted polish, then
    SOSCF from the last density. Returns (final mf object, label)."""
    if spin > 0:
        mf = make_mf().newton(); mf.max_cycle = 100; mf.callback = cnt
        mf.kernel()
        if mf.converged:
            return mf, "newton"
    mf = make_mf(); mf.callback = cnt
    mf.level_shift = 0.0; mf.damp = 0.0
    mf.kernel()
    if mf.converged:
        return mf, "clean"
    dm = mf.make_rdm1(); mf.level_shift = 0.2; mf.damp = 0.4; mf.kernel(dm)
    dm = mf.make_rdm1(); mf.level_shift = 0.0; mf.damp = 0.0; mf.kernel(dm)
    if mf.converged:
        return mf, "stab+polish"
    dm = mf.make_rdm1()
    m2 = make_mf().newton(); m2.max_cycle = 100; m2.callback = cnt
    m2.kernel(dm0=dm)
    return m2, "newton(fallback)"


def cf_mf_factory(mol, spin, max_cycle, conv_tol, diis_space=None, grid=""):
    E = engine()
    from pyscf.dft import UKS, RKS

    def make():
        if spin > 0:
            m = UKS(mol); m.get_veff = types.MethodType(E["U"], m)
        else:
            m = RKS(mol); m.get_veff = types.MethodType(E["R"], m)
        m.max_cycle = max_cycle; m.conv_tol = conv_tol
        if diis_space:
            m.diis_space = diis_space
        if grid:
            m.grids.level = int(grid)
        return m
    return make


# ------------------------------------------------------------------ measurements
def s2_from_dm(mol, dm):
    """<S^2> of a single determinant from its spin density matrices:
       <S^2> = Sz(Sz+1) + N_beta - Tr(P_a S P_b S).   0 for a restricted (2D) density matrix."""
    import numpy as np
    dm = np.asarray(dm)
    if dm.ndim == 2:
        return 0.0
    S = mol.intor_symmetric("int1e_ovlp")
    da, db = dm[0], dm[1]
    na = float(np.einsum("ij,ji->", da, S)); nb = float(np.einsum("ij,ji->", db, S))
    sz = 0.5 * (na - nb)
    return float(sz * (sz + 1.0) + nb - np.einsum("ij,jk,kl,li->", da, S, db, S))


def norm_diag(mf, chunk=20000):
    """Normalization of the model (B03) exchange hole at the converged density.

    For each spin, the hole is -c exp(-a|r'-b|) with (a, b, c) from the engine's own
    get_B03_params(rho_s, Q_used_s, e_x^s), Q_used being the lambda-mixed curvature exactly as in
    get_exc_CF. Its integral is -N_s(r) with N_s = 8 pi c / a^3 (N_s = 1 for a normalized hole;
    checked on the H atom, where the B03 hole is exact). Returns
        dev    = sum_s INT rho_s |N_s - 1| d^3r / N_e     (density-weighted mean |N+1| of the hole)
        signed = sum_s INT rho_s (N_s - 1)  d^3r / N_e
    """
    import numpy as np, jax
    from pyscf.dft import numint
    E = engine(); CF = E["CF"]
    mol = mf.mol
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 2:
        dm = np.asarray((dm * 0.5, dm * 0.5))
    g = mf.grids
    if g.coords is None:
        g.build()
    coords, w = g.coords, g.weights
    exx = np.asarray(E["hfx"].get_hf_density(mol, dm, coords=coords, weights=w).exx)   # (2, N)

    vB03 = jax.jit(jax.vmap(CF.get_B03_params))
    vrc = jax.jit(jax.vmap(CF.calc_rc_exact))
    floor = CF.RHO_FLOOR
    dev = sgn = tot = 0.0
    for s0 in range(0, len(w), chunk):
        s1 = min(s0 + chunk, len(w))
        ao = numint.eval_ao(mol, coords[s0:s1], deriv=2)
        rr = [numint.eval_rho(mol, ao, dm[s], xctype="Meta-GGA", with_lapl=True) for s in (0, 1)]
        rho_tot = rr[0][0] + rr[1][0]
        for s in (0, 1):
            rho, dx, dy, dz, lap, tau = rr[s]
            ex = exx[s, s0:s1]
            keep = (rho_tot > CF.RHO_MIN) & (rho > 1e-10) & (ex < -floor)
            if not keep.any():
                continue
            rho, lap, tau, ex = rho[keep], lap[keep], tau[keep], ex[keep]
            G = (dx**2 + dy**2 + dz**2)[keep]
            D = 2.0 * tau - 0.25 * G / rho                     # as in get_exc_CF
            Q = (lap - 2.0 * D) / 6.0
            if LAMBD != 0.0:
                kf = (3.0 * np.pi**2 * rho) ** (1.0 / 3.0)
                QN = 0.5 * rho * kf**2 * np.asarray(vrc(rho, ex / rho))
                Q = (1.0 - LAMBD) * Q + LAMBD * QN
            a, b, c = (np.asarray(t) for t in vB03(rho, Q, ex))
            N = 8.0 * np.pi * c / a**3
            ok = np.isfinite(N)
            ww = (w[s0:s1][keep] * rho)[ok]
            dev += float(np.sum(ww * np.abs(N[ok] - 1.0)))
            sgn += float(np.sum(ww * (N[ok] - 1.0)))
            tot += float(np.sum(ww))
    return (dev / tot, sgn / tot) if tot > 0 else (float("nan"), float("nan"))


def release():
    """Free memory between systems. Each system (and each norm_diag call) compiles new JAX
    functions, whose executables JAX keeps cached; in one long process this grew to >4 GB over
    the 37 systems and an OOM kill followed. Clearing the caches only forces recompilation; it
    does not change any number. Recompiling costs 1-3 min per system, so the caches are cleared
    only when the resident memory exceeds CFMEMCLEAR MB (default 3500)."""
    import gc
    gc.collect()
    try:
        rss_mb = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except Exception:
        rss_mb = float("inf")
    if rss_mb < float(os.environ.get("CFMEMCLEAR", "3500")):
        return
    print(f"[release] RSS {rss_mb:.0f} MB: clearing JAX caches", flush=True)
    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass
    gc.collect()


# ------------------------------------------------------------------ csv helpers
def ensure(path, comment, cols):
    if not os.path.exists(path):
        with open(path, "a") as f:
            f.write(f"# {comment}\n{','.join(cols)}\n")


def done_names(path):
    d = set()
    if os.path.exists(path):
        for ln in open(path):
            if ln.startswith("#") or "," not in ln:
                continue
            p = ln.strip().split(",")
            if p[0] not in ("system", "molecule", "species"):
                d.add(p[0])
    return d


def append(path, row):
    with open(path, "a") as f:
        f.write(",".join(str(x) for x in row) + "\n")


class Budget:
    def __init__(self, hours):
        self.t0 = time.time(); self.h = hours

    def over(self):
        return self.h is not None and (time.time() - self.t0) > self.h * 3600.0


def parse_opts(argv):
    budget, rest = None, []
    it = iter(argv)
    for a in it:
        if a == "--budget":
            budget = float(next(it))
        else:
            rest.append(a)
    return Budget(budget), rest


# ------------------------------------------------------------------ subcommands
def cmd_energies(args, budget):
    L = literals("bench_energies.py", ["ATOMS", "MOLECULES"])
    systems = [(a, "atom", s, a) for a, s in L["ATOMS"].items()]
    for m, (sp, pos) in L["MOLECULES"].items():
        els = atoms_of(m)
        systems.append((m, "molecule", sp, [[el, tuple(pos[i])] for i, el in enumerate(els)]))
    if args:
        systems = [t for t in systems if t[0] in args]
        if not systems:
            sys.exit(f"unknown system(s) {args}")
    out = os.path.join(OUTDIR, f"energies_lambd{LTAG}.csv")
    ensure(out, f"ENERGIES | cc-pVTZ | lambda={LAMBD} | grid={GRID or 'default(3)'} | "
                f"normdev = density-weighted mean |N+1| of the model exchange hole",
           ["system", "kind", "spin", "E_tot_Ha", "converged", "how", "cycles", "secs",
            "S2", "S2_exact", "normdev", "norm_signed", "diag_secs"])
    done = done_names(out)
    print(f"[energies] lambda={LAMBD} -> {out}; {len(done)} done, {len(systems)} targets", flush=True)
    from pyscf import gto
    for name, kind, spin, spec in systems:
        if name in done:
            continue
        if budget.over():
            print("[energies] time budget reached; run the same command again to continue", flush=True)
            return
        t0 = time.time(); cnt = CycleCounter()
        e, conv, how, s2, nd, ns = float("nan"), False, "-", float("nan"), float("nan"), float("nan")
        mf = None
        try:
            mol = gto.M(atom=spec, spin=spin, basis="cc-pVTZ", verbose=0)
            mf, how = ladder(cf_mf_factory(mol, spin, 100, 1e-9, 8, GRID), spin, cnt)
            e, conv = float(mf.e_tot), bool(mf.converged)
        except Exception as ex:
            how = f"EXC:{type(ex).__name__}"
            print(f"[{name}] EXCEPTION {type(ex).__name__}: {ex}", flush=True)
        secs = time.time() - t0
        t1 = time.time()
        if mf is not None:
            try:
                s2 = s2_from_dm(mol, mf.make_rdm1())
                nd, ns = norm_diag(mf)
            except Exception as ex:
                print(f"[{name}] diagnostic failed: {type(ex).__name__}: {ex}", flush=True)
        dsecs = time.time() - t1
        s2x = 0.5 * spin * (0.5 * spin + 1.0)
        append(out, [name, kind, spin, f"{e:.10f}", conv, how, cnt.n, f"{secs:.1f}",
                     f"{s2:.6f}", f"{s2x:.4f}", f"{nd:.6e}", f"{ns:.6e}", f"{dsecs:.1f}"])
        print(f"[{name}] E={e:.8f} conv={conv} how={how} cycles={cnt.n} {secs:.0f}s "
              f"<S2>={s2:.4f} (exact {s2x:.2f}) |N+1|={nd:.4e}", flush=True)
        mf = None; release()
    print("[energies] ALL DONE", flush=True)


def cmd_diatomics(args, budget):
    D = literals("bench_density.py", ["DIATOMICS"])["DIATOMICS"]
    if "--all" in args:
        names = list(D)
    elif args:
        names = [a for a in args if a in D]
        if not names:
            sys.exit(f"unknown molecule(s) {args}; choose from {list(D)}")
    else:
        names = [m for m, (sp, R) in D.items() if sp > 0]
    out = os.path.join(OUTDIR, f"diatomics_s2_lambd{LTAG}.csv")
    ensure(out, f"DIATOMICS | aug-cc-pVTZ | lambda={LAMBD} | SCF ladder of bench_dipoles.run_cf "
                f"(unconstrained; the C2v occupation constraint changes E by <1e-7 Eh)",
           ["molecule", "spin", "E_tot_Ha", "converged", "how", "cycles", "secs", "S2", "S2_exact"])
    done = done_names(out)
    print(f"[diatomics] lambda={LAMBD} -> {out}; {len(done)} done, {len(names)} targets", flush=True)
    from pyscf import gto
    for name in names:
        if name in done:
            continue
        if budget.over():
            print("[diatomics] time budget reached; run again to continue", flush=True)
            return
        spin, R = D[name]
        els = atoms_of(name)
        mol = gto.M(atom=[[els[0], (0.0, 0.0, 0.0)], [els[1], (0.0, 0.0, R)]],
                    spin=spin, basis="aug-cc-pVTZ", verbose=0)
        t0 = time.time(); cnt = CycleCounter()
        e, conv, how, s2 = float("nan"), False, "-", float("nan")
        try:
            mf, how = ladder(cf_mf_factory(mol, spin, 200, 1e-8), spin, cnt)
            e, conv = float(mf.e_tot), bool(mf.converged)
            s2 = s2_from_dm(mol, mf.make_rdm1())
        except Exception as ex:
            how = f"EXC:{type(ex).__name__}"
            print(f"[{name}] EXCEPTION {type(ex).__name__}: {ex}", flush=True)
        secs = time.time() - t0
        s2x = 0.5 * spin * (0.5 * spin + 1.0)
        append(out, [name, spin, f"{e:.10f}", conv, how, cnt.n, f"{secs:.1f}", f"{s2:.6f}", f"{s2x:.4f}"])
        print(f"[{name}] E={e:.8f} conv={conv} how={how} {secs:.0f}s <S2>={s2:.4f} (exact {s2x:.2f})",
              flush=True)
        mf = None; release()
    print("[diatomics] ALL DONE", flush=True)


def cmd_bh76(args, budget):
    import bh76_lib as B
    species = B.load_species()
    uniq = B.unique_species()
    opens = [n for n in uniq if species[n][1] > 1]
    nel = {n: B.build_mol(n, "sto-3g", species=species).nelectron for n in opens}
    opens.sort(key=lambda n: nel[n])                      # smallest first
    if "--list" in args or not args:
        print(f"{len(opens)} open-shell BH76 species (smallest first):")
        for n in opens:
            print(f"  {n:12s} charge={species[n][0]:+d} mult={species[n][1]}  electrons={nel[n]}")
        if not args:
            print("\nusage: bh76-s2 --all | NAME ...   (names are case-sensitive)")
        return
    targets = opens if "--all" in args else [a for a in args if a in opens]
    if not targets:
        sys.exit(f"no open-shell BH76 species among {args}")
    out = os.path.join(OUTDIR, f"bh76_s2_lambd{LTAG}.csv")
    dmdir = os.path.join(OUTDIR, f"bh76_dm_lambd{LTAG}")
    os.makedirs(dmdir, exist_ok=True)
    ensure(out, f"BH76 open-shell species | cc-pVTZ | lambda={LAMBD} | Table 4 SCF solutions; "
                f"dE_Ha = E - E(Table 4)",
           ["species", "mult", "E_tot_Ha", "E_ref_Ha", "dE_Ha", "S2", "S2_exact", "converged",
            "secs", "source"])
    done = done_names(out)
    # Table 4 energies: a recomputed solution must match them
    ref = {}
    rpath = os.path.join(HERE, "data", f"paper_bh76_cf_lambda{LTAG}.csv")
    if os.path.exists(rpath):
        import csv
        ref = {r["species"]: float(r["E_tot_Ha"]) for r in csv.DictReader(l for l in open(rpath) if l[0] != "#")}
    # bench_barriers.py writes its own resumable CSV in the engine folder; a species already in it
    # is skipped there, so a row without a saved density (interrupted earlier) must be removed
    mtag = f"cf_lambd{LAMBD}"
    bench_csv = os.path.join(ENGINE, f"barriers_ccpvtz_{mtag}.csv")

    def bench_row(name):
        if os.path.exists(bench_csv):
            for ln in open(bench_csv):
                p = ln.strip().split(",")
                if p and p[0] == name:
                    return p
        return None

    def drop_bench_row(name):
        if os.path.exists(bench_csv):
            keep = [ln for ln in open(bench_csv) if ln.split(",")[0] != name]
            open(bench_csv, "w").writelines(keep)

    import numpy as np
    for name in targets:
        if name in done:
            continue
        if budget.over():
            print("[bh76-s2] time budget reached; run again to continue", flush=True)
            return
        # index in the unique list keeps 'C2H5' and 'c2h5' apart on case-insensitive file systems
        dmfile = os.path.join(dmdir, f"{uniq.index(name):03d}_{name}.npz")
        t0 = time.time()
        if not os.path.exists(dmfile):
            drop_bench_row(name)
            env = dict(os.environ, CFSAVEDM=dmfile, CFLAMBD=str(LAMBD), CFMETHOD="cf")
            env.pop("CFDM0", None)
            print(f"[bh76-s2] {name}: running bench_barriers.py --sys {name}", flush=True)
            subprocess.run([sys.executable, "-u", os.path.join(ENGINE, "bench_barriers.py"),
                            "--sys", name], cwd=ENGINE, env=env)
        mult = species[name][1]
        s2x = 0.25 * (mult - 1) * (mult + 1)
        row = bench_row(name)
        e = float(row[5]) if row and row[5] not in ("", "nan") else float("nan")
        conv = bool(row and row[6] == "True")
        eref = ref.get(name, float("nan"))
        if os.path.exists(dmfile):
            dm = np.load(dmfile)["dm"]
            s2 = s2_from_dm(B.build_mol(name, "cc-pVTZ", species=species), dm)
        else:
            s2 = float("nan")
        dE = e - eref
        append(out, [name, mult, f"{e:.10f}", f"{eref:.10f}", f"{dE:.1e}", f"{s2:.6f}",
                     f"{s2x:.4f}", conv, f"{time.time()-t0:.1f}", "computed"])
        flag = "" if abs(dE) < 1e-6 else "   <-- NOT the Table 4 solution (|dE| >= 1e-6 Eh)"
        print(f"[bh76-s2] {name}: <S2>={s2:.4f} (exact {s2x:.2f}) conv={conv} dE={dE:+.1e}{flag}",
              flush=True)
    print("[bh76-s2] ALL DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__); sys.exit(0)
    budget, rest = parse_opts(sys.argv[2:])
    cmd = {"energies": cmd_energies, "diatomics": cmd_diatomics, "bh76-s2": cmd_bh76}.get(sys.argv[1])
    if cmd is None:
        sys.exit(f"unknown subcommand {sys.argv[1]!r}; see --help")
    print(f"[bench_diagnostics] engine={ENGINE}  out={OUTDIR}  lambda={LAMBD}", flush=True)
    cmd(rest, budget)
