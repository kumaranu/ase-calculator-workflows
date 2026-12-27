"""Run GPAW in a separate Python process with its own thread environment."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
import gpaw
from gpaw import GPAW


def main(output: Path) -> None:
    settings = json.loads((output / "gpaw-input.json").read_text())
    atoms = read(output / "geometry.xyz")
    atoms.center(vacuum=settings["gpaw_vacuum"])
    unpaired = settings["multiplicity"] - 1
    atoms.set_initial_magnetic_moments([unpaired / len(atoms)] * len(atoms))
    occupations = {"name": "fermi-dirac", "width": 0.0}
    if unpaired:
        occupations["fixmagmom"] = True
    calc = GPAW(
        mode="fd",
        xc="PBE",
        h=settings["gpaw_grid_spacing"],
        charge=settings["charge"],
        spinpol=bool(unpaired),
        occupations=occupations,
        symmetry="off",
        txt=str(output / "gpaw.log"),
    )
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    moment = float(atoms.get_magnetic_moment()) if unpaired else 0.0
    if not math.isfinite(energy):
        raise RuntimeError("GPAW did not return a finite energy.")
    if not math.isfinite(moment) or not math.isclose(moment, unpaired, abs_tol=1e-6):
        raise RuntimeError("GPAW did not retain the requested spin projection.")
    (output / "gpaw-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "gpaw_version": gpaw.__version__,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
