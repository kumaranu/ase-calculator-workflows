"""Run a local ORB v3 checkpoint in an isolated Python process."""

from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from orb_models.forcefield import pretrained
from orb_models.forcefield.inference.calculator import ORBCalculator
import torch

from _mace_common import checksum


def main(output: Path) -> None:
    settings = json.loads((output / "orb-input.json").read_text())
    orb_version = version("orb-models")
    if orb_version != "0.7.0":
        raise RuntimeError("orb-models 0.7.0 is required.")
    model_path = Path(settings["orb_model_path"])
    model_checksum = checksum(model_path)
    device = settings["orb_device"] or "cpu"
    torch.set_num_threads(settings["nprocs"])
    model, adapter = pretrained.orb_v3_conservative_inf_omat(
        weights_path=str(model_path), device=device, precision="float32-highest", compile=False)
    atoms = read(output / "geometry.json", format="json")
    atoms.calc = ORBCalculator(model, atoms_adapter=adapter, device=device)
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("ORB did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("ORB checkpoint changed during the calculation.")
    (output / "orb-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "orb_version": orb_version,
        "model_sha256": model_checksum,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
