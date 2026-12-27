"""Isolate the Psi4 Python API and its process-global state."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.calculators.psi4 import Psi4
from ase.io import read
import psi4


def main(output: Path) -> None:
    config = json.loads((output / "psi4-input.json").read_text())
    atoms = read(output / "geometry.xyz")
    atoms.calc = Psi4(
        label="calculation",
        directory=str(output),
        method=config["method"],
        basis=config["basis"],
        charge=config["charge"],
        multiplicity=config["multiplicity"],
        reference="uhf" if config["multiplicity"] > 1 else "rhf",
        num_threads=config["nprocs"],
    )
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("Psi4 did not return a finite energy.")
    (output / "psi4-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "psi4_version": psi4.__version__,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
