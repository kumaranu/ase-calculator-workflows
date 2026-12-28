"""Run a local compiled NequIP model in an isolated Python process."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
import nequip
from nequip.integrations.ase import NequIPCalculator
from packaging.version import Version
import torch

from _mace_common import checksum


def main(output: Path) -> None:
    settings = json.loads((output / "nequip-input.json").read_text())
    if not Version("0.19.3") <= Version(nequip.__version__) < Version("0.20"):
        raise RuntimeError("NequIP 0.19.3 through 0.19.x is required.")
    model_path = Path(settings["nequip_model_path"])
    model_checksum = checksum(model_path)
    torch.set_num_threads(settings["nprocs"])
    atoms = read(output / "geometry.json", format="json")
    length_factor = settings["nequip_length_units_to_angstrom"]
    # NequIP 0.19.3 converts output units but passes input coordinates through unchanged.
    atoms.positions[:] /= length_factor
    atoms.set_cell(atoms.cell / length_factor)
    atoms.calc = NequIPCalculator.from_compiled_model(
        compile_path=str(model_path),
        device=settings["nequip_device"] or "cpu",
        chemical_species_to_atom_type_map=settings["nequip_species_map"] or True,
        energy_units_to_eV=settings["nequip_energy_units_to_ev"],
        length_units_to_A=length_factor,
    )
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("NequIP did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("NequIP compiled model changed during the calculation.")
    (output / "nequip-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "nequip_version": nequip.__version__,
        "model_sha256": model_checksum,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
