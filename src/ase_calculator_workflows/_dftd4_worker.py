"""Evaluate a DFT-D4 dispersion correction in an isolated Python process."""

import json
import math
from pathlib import Path
import sys

from ase.io import read
import dftd4
from dftd4.ase import DFTD4


def main(output: Path) -> None:
    settings = json.loads((output / "dftd4-input.json").read_text())
    atoms = read(output / "geometry.xyz", format="xyz")
    charges = [0.0] * len(atoms)
    charges[0] = settings["charge"]
    atoms.set_initial_charges(charges)
    atoms.calc = DFTD4(method=settings["method"])
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("DFT-D4 did not return a finite energy.")
    (output / "dftd4-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "dftd4_version": dftd4.__version__,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
