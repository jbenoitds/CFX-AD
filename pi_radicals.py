"""
Fixed orientation of the pi hole in the ten 2Pi radicals of the 28-diatomic set.

In a 2Pi radical the singly occupied pi orbital may lie in any plane containing the bond, and an
unconstrained SCF picks one arbitrarily. The energy and the dipole moment do not depend on it, but
INT |rho_DFT - rho_CCSD| does: if the two densities have their holes in different planes, the error
measures the angle between them. Both calculations are therefore run in C2v with the unpaired pi
electron in the B1 component. The occupation per irreducible representation is taken from UHF.

CFPIFIX=0 turns this off; bench_density.py then writes to a separate CSV (suffix _freepi).
"""
import os

PI_RADICALS = ("OH", "LiO", "NO", "CF", "FO", "PO", "HS", "NS", "SF", "ClO")
FIX = os.environ.get("CFPIFIX", "1") not in ("0", "", "false", "False")


def is_fixed(MOL):
    return FIX and MOL in PI_RADICALS


def mol_kwargs(MOL):
    """Extra arguments of gto.M for this molecule."""
    return {"symmetry": "C2v"} if is_fixed(MOL) else {}


def b1_occupation(mol, max_memory=2000):
    """{irrep: (n_alpha, n_beta)} of the UHF ground state, with the unpaired pi electron in B1."""
    mf = mol.UHF(); mf.conv_tol = 1e-9; mf.max_memory = max_memory; mf.kernel()
    n = {k: [int(x) for x in v] for k, v in mf.get_irrep_nelec().items()}
    for k in ("A1", "A2", "B1", "B2"):
        n.setdefault(k, [0, 0])
    open_shell = [k for k in n if n[k][0] - n[k][1] == 1]
    if open_shell == ["B2"]:                       # same state, hole in the other plane
        n["B1"], n["B2"] = n["B2"], n["B1"]
    elif open_shell == ["A1"]:                     # UHF stopped on a 2Sigma state
        n["A1"][0] -= 1; n["B1"][0] += 1
    elif open_shell != ["B1"]:
        raise RuntimeError(f"unexpected open shell in UHF: {n}")
    return {k: tuple(v) for k, v in n.items()}
