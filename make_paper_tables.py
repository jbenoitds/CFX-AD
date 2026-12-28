"""
Rebuild the tables of the paper from the published numbers in data/paper_*.csv (no calculation).

  python make_paper_tables.py                print every table
  python make_paper_tables.py 5 S1           print only these

Tables 2, 3, 4 (BH76 part), 5, S1, S2, S3, S4, S5 (energy part; for its first part
run bench_exactE.py ranges) and S6, plus "fd", the comparison of automatic and finite-difference derivatives.
Needs only NumPy. Reference values are read from bench_energies.py and data/bh76_reference_gmtkn55.csv.
"""
import ast, csv, gzip, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data", "paper_")


def rows(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(DATA + name, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


L = {n.targets[0].id: ast.literal_eval(n.value)
     for n in ast.parse(open(os.path.join(HERE, "bench_energies.py"), encoding="utf-8").read()).body
     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
     and n.targets[0].id in ("EXPT_AE", "GROUP1", "GROUP2", "EXACT_ATOM", "PRETTY", "HARTREE2KCAL")}
EXACT, EXPT, SINGLE, MULT, PRETTY = (L[k] for k in ("EXACT_ATOM", "EXPT_AE", "GROUP1", "GROUP2", "PRETTY"))
LAMS = ("0.00", "0.05", "0.10", "0.15", "0.20", "0.25", "0.30")


def energies(lam, tag=""):
    return {r["system"]: r for r in rows(f"energies_cf_{tag}lambda{lam}.csv")}


def atomization(E):
    out = {}
    for m in EXPT:
        parts = [a for a, n in re.findall(r"([A-Z][a-z]*)(\d*)", m) for _ in range(int(n or 1))]
        out[m] = (sum(E[a] for a in parts) - E[m]) * L["HARTREE2KCAL"]
    return out


def errors(E, group):
    ae = atomization(E); return np.array([ae[m] - EXPT[m] for m in group])


def E_of(r, key="E_tot_Ha"):
    return {k: float(v[key]) for k, v in r.items()}


def table2():
    a, b = E_of(energies("0.00")), E_of(energies("0.20"))
    for x in EXACT:
        print(f"{x:3s}{EXACT[x]:10.3f}{a[x]:10.3f}{a[x]-EXACT[x]:+8.3f}{b[x]:10.3f}{b[x]-EXACT[x]:+8.3f}")
    print("MAE", *(f"{np.mean([abs(e[x]-EXACT[x]) for x in EXACT]):.4f}" for e in (a, b)))


def table3():
    p = {r["system"]: r for r in rows("energies_pbe_pbeh.csv")}
    cols = [E_of(energies("0.00")), E_of(energies("0.20")), E_of(p, "E_PBE"), E_of(p, "E_PBEh")]
    print("          CFX  CFXmix   PBE    PBEh   Expt"); ae = [atomization(c) for c in cols]
    for m in EXPT:
        print(f"{PRETTY.get(m, m):6s}" + "".join(f"{x[m]:7.1f}" for x in ae) + f"{EXPT[m]:7d}")
    for n, g in (("single", SINGLE), ("mult.", MULT), ("all", list(EXPT))):
        print(f"{n:6s}" + "".join(f"{abs(errors(c, g)).mean():7.1f}" for c in cols))


def table4():
    sys.path.insert(0, HERE); import bh76_lib as B
    m = {r["species"]: r for r in rows("bh76_pbe_pbeh_scan.csv")}
    cols = [("CFX", E_of({r["species"]: r for r in rows("bh76_cf_lambda0.00.csv")})),
            ("CFXmix", E_of({r["species"]: r for r in rows("bh76_cf_lambda0.20.csv")}))]
    cols += [(k[2:], E_of(m, k)) for k in ("E_PBE", "E_PBEh", "E_SCAN")]
    print("BH76 (kcal/mol)   MAE     MSE   HTBH38  NHTBH38")
    for n, E in cols:
        e = {i: 627.5095 * sum(c * E[s] for s, c in t) - v for i, t, v, _ in B.load_reactions()}
        f = lambda k: np.mean([abs(x) for i, x in e.items() if k(i)])
        print(f"{n:14s}{f(lambda i: True):7.2f}{np.mean(list(e.values())):8.2f}{f(lambda i: i > 38):8.2f}{f(lambda i: i <= 38):8.2f}")


def table5():
    print("lambda  atoms | MAE single mult. all | MSE single mult. all | <|N+1|>  <N+1>")
    for l in LAMS:
        r = energies(l); E = E_of(r); g = (SINGLE, MULT, list(EXPT)); d = [errors(E, x) for x in g]
        nd = [np.mean([float(r[m][k]) for m in EXPT]) for k in ("normdev", "norm_signed")]
        print(f"{l}   {np.mean([abs(E[x]-EXACT[x]) for x in EXACT]):.4f}  " + "".join(f"{abs(x).mean():6.1f}" for x in d)
              + "  " + "".join(f"{x.mean():+6.1f}" for x in d) + f"   {nd[0]:.3f}  {-nd[1]:+.3f}")


def spin_table(r, key):
    for x in r:
        print(f"{x[key]:10s}{float(x['S2_exact']):6.2f}{float(x['S2_cfx']):9.4f}{float(x['S2_cfxmix']):9.4f}")


def tableS1():
    a, b = energies("0.00"), energies("0.20")
    spin_table([dict(s=PRETTY.get(k, k), S2_exact=v["S2_exact"], S2_cfx=v["S2"], S2_cfxmix=b[k]["S2"])
                for k, v in a.items() if v["spin"] != "0"], "s")


def tableS4():
    r = rows("timing.csv"); tot = {}
    print("          cycles  wall (s), total  compile (s), total  / PBE")
    for m in ("pbe", "pbeh", "cfx", "cfxmix"):
        x = [q for q in r if q["method"] == m]; c, w, j = ([float(q[k]) for q in x] for k in ("cycles", "wall_s", "compile_s"))
        tot[m] = sum(w); print(f"{m:8s}{np.mean(c):7.1f}{np.mean(w):9.1f} ({sum(w):.0f}){np.mean(j):9.0f} ({sum(j):.0f})  {tot[m]/tot['pbe']:.1f}")


def tableS5():
    for n, l in (("CFX", "0.00"), ("CFXmix", "0.20")):
        a, b = E_of(energies(l)), E_of(energies(l, "exactE_")); x, y = atomization(a), atomization(b)
        d = [1000 * abs(b[k] - a[k]) for k in EXACT]; m = [abs(y[k] - x[k]) for k in x]
        print(f"{n:7s} atoms max/mean {max(d):.2f}/{np.mean(d):.2f} mEh; atomization {max(m):.2f}/{np.mean(m):.2f} kcal/mol")


def tableS6():
    o = {r["system"]: r for r in rows("energies_pbe_orbitals.csv")}; p = {r["system"]: r for r in rows("energies_pbe_pbeh.csv")}
    s = [E_of(energies("0.00")), E_of(energies("0.20")), E_of(p, "E_PBEh")]
    c = [(E_of(o, f"E_{k}_on_PBE"), e) for k, e in zip(("CFX", "CFXmix", "PBEh"), s)]
    ae = [(atomization(x), atomization(y)) for x, y in c]
    print("       CFX: PBE orb., SCF, change | CFXmix | PBEh")
    for m in EXPT:
        print(f"{PRETTY.get(m, m):6s}" + " |".join(f"{x[m]:7.1f}{y[m]:7.1f}{y[m]-x[m]:+7.2f}" for x, y in ae))
    print("MAE   " + " |".join(f"{abs(errors(x, EXPT)).mean():7.1f}{abs(errors(y, EXPT)).mean():7.1f}       " for x, y in c))
    print("mean |change|" + "".join(f"{np.mean([abs(y[m]-x[m]) for m in EXPT]):8.2f}" for x, y in ae))


def fd():
    r = rows("derivatives.csv.gz")
    print("worst of the 14 derivatives at each point, relative error (h = 1e-4 |x|)\n"
          "system lambda density            points  median   90%      max")
    for s in ("B", "OHH"):
        for l in ("0.0", "0.2"):
            pts = {}
            for q in r:
                if q["system"] == s and q["lambda"] == l and q["step"] == "relative":
                    k = q["point"], float(q["rho"]); pts[k] = max(pts.get(k, 0.0), float(q["relative"]))
            for n, a, b in (("< 1e-6", 0, 1e-6), ("1e-6 to 10", 1e-6, 10), ("> 10", 10, 1e9)):
                v = np.array([e for (p, rho), e in pts.items() if a < rho <= b])
                print(f"{PRETTY.get(s, 'H2O' if s == 'OHH' else s):6s} {l}    {n:16s}{len(v):7d}  {np.median(v):.1e}  {np.quantile(v, .9):.1e}  {v.max():.1e}")


T = {"2": table2, "3": table3, "4": table4, "5": table5, "S1": tableS1,
     "S2": lambda: spin_table(rows("spin_bh76.csv"), "species"),
     "S3": lambda: spin_table(rows("spin_diatomics.csv"), "molecule"), "S4": tableS4, "S5": tableS5, "S6": tableS6, "fd": fd}
for t in sys.argv[1:] or T:
    print(f"\n== {'Derivatives' if t == 'fd' else 'Table ' + t}"); T[t]()
