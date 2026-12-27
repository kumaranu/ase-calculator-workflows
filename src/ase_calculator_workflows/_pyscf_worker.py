"""Isolate the PySCF Python API and its process-global thread settings."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from ase.units import Hartree
import pyscf
from pyscf import dft, gto, lib, scf


def main(output: Path) -> None:
    config = json.loads((output / "pyscf-input.json").read_text())
    atoms = read(output / "geometry.xyz")
    lib.num_threads(config["nprocs"])
    molecule = gto.M(
        atom=[(atom.symbol, tuple(atom.position)) for atom in atoms],
        basis=config["basis"],
        charge=config["charge"],
        spin=config["multiplicity"] - 1,
        unit="Angstrom",
        output=str(output / "pyscf.log"),
        verbose=4,
    )
    unrestricted = config["multiplicity"] > 1
    method = config["method"].upper()
    if method == "HF":
        calculation = scf.UHF(molecule) if unrestricted else scf.RHF(molecule)
    else:
        calculation = dft.UKS(molecule) if unrestricted else dft.RKS(molecule)
        calculation.xc = method
    calculation.chkfile = str(output / "pyscf.chk")
    energy = float(calculation.kernel()) * Hartree
    molecule.stdout.flush()
    if not calculation.converged:
        raise RuntimeError("PySCF SCF calculation did not converge.")
    if not math.isfinite(energy):
        raise RuntimeError("PySCF did not return a finite energy.")
    (output / "pyscf-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "pyscf_version": pyscf.__version__,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
