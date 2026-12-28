"""Run a local MatterSim checkpoint in an isolated Python process."""

from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from mattersim.forcefield import MatterSimCalculator, Potential
import torch

from _mace_common import checksum


def main(output: Path) -> None:
    settings = json.loads((output / "mattersim-input.json").read_text())
    mattersim_version = version("mattersim")
    if mattersim_version != "1.2.5":
        raise RuntimeError("MatterSim 1.2.5 is required.")
    model_path = Path(settings["mattersim_model_path"])
    model_checksum = checksum(model_path)
    device = settings["mattersim_device"] or "cpu"
    torch.set_num_threads(settings["nprocs"])
    potential = Potential.from_checkpoint(str(model_path), device=device, load_training_state=False)
    atoms = read(output / "geometry.json", format="json")
    atoms.calc = MatterSimCalculator(potential=potential, device=device, compute_stress=False)
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("MatterSim did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("MatterSim checkpoint changed during the calculation.")
    (output / "mattersim-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "mattersim_version": mattersim_version,
        "model_sha256": model_checksum,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
