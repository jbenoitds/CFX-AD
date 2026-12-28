# CFX: self-consistent correlation-factor functional in JAX + PySCF

Code for the paper

> J.-B. Deville-Stoetzel, P.-O. Roy and M. Ernzerhof, *Automatic Differentiation for
> Self-Consistent Calculations with Complex Exchange–Correlation Functionals: The Correlation
> Factor Model as a Test Case* (submitted to J. Chem. Theory Comput.).

The exchange–correlation energy density of the correlation factor (CF) model is written in JAX as
one function of 14 ingredients per grid point. Its derivatives, obtained with `jax.value_and_grad`,
give the XC potential, which is passed to PySCF as a custom `get_veff`. Two variants:

| variant | `CFLAMBD` | |
|---|---|---|
| **CFX** | `0.0` (default) | B03 exchange hole in the correlation factor |
| **CFXmix** | `0.2` | 20 % of the normalized Becke–Roussel hole curvature mixed into Q |

## Project history

Developed from May 2025 to October 2026 in Prof. Matthias Ernzerhof's group (Université de Montréal), during J.-B. Deville-Stoetzel's research internships and MSc. The code was kept locally, without version control, until it was published here in November 2026. The AI assistant Claude was used to help find exact closed forms for expressions that had previously been fitted, and to review the code. This README was edited with Claude's help.

## Requirements

Python 3.10, PySCF 2.14, JAX 0.6.2 (CPU, double precision), NumPy, attrs, matplotlib. Linux or
WSL (the BH76 driver uses `SIGALRM`). The run scripts call `python`; set `PY=/path/to/python` to
use another interpreter.

## Files

**Engine**

| file | content |
|---|---|
| `CFXm_jax.py` | the functional: CF coefficients, exact moments of the Becke–Roussel hole, the exact inversions, `U_energy_and_grad` |
| `B03_jax.py` | the B03 non-normalized hole: exact inversion `_solve_x_b03` (used) and the Arbuznikov–Kaupp fit `B03_fit` |
| `get_veff.py` | `U_get_veff` / `R_get_veff`: ingredients on the grid, J + Vxc for PySCF |
| `fock.py` | XC matrix from the derivatives with respect to each ingredient |
| `hfx_density.py` | exact-exchange energy density on the grid, from DeepMind's DM21 code (Apache 2.0) |

`bash verify_engine.sh` checks these five files against `ENGINE_MD5.txt`.

**Benchmarks** (each driver documents its options in its header)

| script | driver | paper |
|---|---|---|
| `run_energies.sh` | `bench_energies.py` | Tables 2 and 3: atomic energies (18 atoms) and atomization energies (19 molecules), cc-pVTZ (CF, PBE, PBEh, SCAN) |
| `run_density.sh` | `bench_density.py` | Table 4: density errors of 28 diatomics, aug-cc-pVTZ, CCSD reference (CF, PBE, PBEh, SCAN) |
| `run_dipoles.sh` | `bench_dipoles.py` | Table 4: dipole moments of the same 28 diatomics |
| `run_bh76.sh` | `bench_barriers.py`, `bench_barriers_mom.py`, `bh76_lib.py` | Table 4: BH76 barrier heights, cc-pVTZ |
| `run_fig1_co.sh` | `fig1_CO.py` | Figure 2, the CO density along the bond axis |
| | `bench_diagnostics.py` | Table 5 (λ scan, normalization of the exchange hole) and Tables S1–S3 (⟨S²⟩) |
| | `bench_timing.py` | Table S4: SCF cycles, wall time and compilation time |
| | `bench_exactE.py` | Table S5: the fit for E against the numerical solution of its defining condition |
| | `bench_pbe_orbitals.py` | Table S6: atomization energies on PBE orbitals |
| | `check_derivatives.py` | automatic derivatives against finite differences, B and H2O |

**Data** (`data/`): BH76 geometries, references and charges/multiplicities from GMTKN55; the
CCSD and PBE/SCAN dipole references of the 28 diatomics; the PBE/SCAN/CCSD densities of CO along
the bond axis; the starting orbitals of the BH76 species listed below. The BH76 geometries are kept
in a tarball because two species names differ only by case (`C2H5`, `c2h5`); `bh76_lib.py` reads
them from it directly.

The `paper_*.csv` files hold the calculated numbers behind the tables and Figure 2; each starts with a
line describing its content. `make_paper_tables.py` rebuilds the tables from them without running any
calculation:

| file in `data/` | used in |
|---|---|
| `paper_energies_cf_lambda0.00.csv` … `0.30.csv` | Tables 2, 3, 5, S1 |
| `paper_energies_pbe_pbeh.csv` | Table 3 (PBE, PBEh) |
| `paper_bh76_cf_lambda0.00.csv`, `0.20.csv`, `paper_bh76_pbe_pbeh_scan.csv` | Table 4 (BH76) |
| `paper_densities_dipoles.csv` | Table 4 (CF densities and dipoles) |
| `paper_figure2_CO_curves.csv` | Figure 2 |
| `paper_spin_bh76.csv`, `paper_spin_diatomics.csv` | Tables S2, S3 |
| `paper_timing.csv` | Table S4 |
| `paper_energies_cf_exactE_lambda0.00.csv`, `0.20.csv` | Table S5 |
| `paper_energies_pbe_orbitals.csv` | Table S6 |
| `paper_derivatives.csv.gz` | finite-difference test of the derivatives (B and H2O, λ = 0 and 0.2) |
| `paper_bh76_pbe_def2qzvp.csv` | PBE/def2-QZVP check of the 76 barriers against GMTKN55 |

**Open-shell cases that need a fixed occupation**

- *Ten ²Π radicals of the diatomic set* (OH, LiO, NO, CF, FO, PO, HS, NS, SF, ClO). The unpaired π
  electron may lie in any plane containing the bond, and the density error depends on the angle
  between the CF and CCSD choices. `pi_radicals.py` puts both in the B1 component of C2v, as in the
  paper. `CFPIFIX=0` removes the constraint; the resulting average is then not well defined.
- *Seven BH76 species* (CFX: RKT04, RKT07, RKT09, RKT10, RKT17, RKT19, ch3fclts; CFXmix: RKT04, RKT07,
  RKT10, RKT17). `bench_barriers_mom.py` starts from the occupied orbitals of the converged solution
  (`data/bh76_start_orbitals.npz`) and keeps the occupation with the maximum overlap method.
  Convergence shows that the solution is stationary for that occupation, not that it is the lowest
  one. `run_bh76.sh` runs these species first.

## Use

```bash
bash run_energies.sh                 # CFX
CFLAMBD=0.2 bash run_energies.sh     # CFXmix
CFMETHOD=pbe0 bash run_density.sh    # PBEh densities; also pbe and scan
python make_paper_tables.py          # the tables, from the numbers in data/
```

`CFMETHOD` works the same way for `run_bh76.sh` and `run_energies.sh`; the default is the CF functional.

Every driver is resumable: rows already in its CSV are skipped, so a run that stops can simply be
started again. Results are written next to the scripts.

The functional on its own, in a PySCF calculation:

```python
import types
from pyscf import gto, dft
import CFXm_jax
CFXm_jax.LAMBD = 0.0                  # set before the first call; one value per process
from get_veff import R_get_veff, U_get_veff

mol = gto.M(atom="Ne", basis="cc-pVTZ")
mf = dft.RKS(mol)
mf.get_veff = types.MethodType(R_get_veff, mf)
mf.conv_tol = 1e-9
mf.kernel()
```

Use `UKS` with `U_get_veff` for open shells.

## Notes

- `LAMBD` and `EXACT_B03` are read when JAX first traces the functional. Changing them after the
  first call has no effect, so each variant needs its own process.
- JAX and the CCSD reference calculations are run in separate processes to keep the peak memory
  low; the benchmarks ran on a laptop with about 3 GB of memory available to them.
- The BH76 set takes about 1.5 days per variant on such a machine.

## Licence

Apache License 2.0 (see `LICENSE`). Copyright 2026 Jean-Benoît Deville-Stoetzel, Pierre-Olivier
Roy and Matthias Ernzerhof. `hfx_density.py` comes from DeepMind's DM21 code (Apache 2.0) and
the BH76 data from GMTKN55; see `NOTICE`.
