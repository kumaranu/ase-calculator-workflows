"""Run a local FAIR-Chem UMA checkpoint in an isolated Python process."""

from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit
import torch

from _mace_common import checksum


def main(output: Path) -> None:
    settings = json.loads((output / "uma-input.json").read_text())
    model_path = Path(settings["uma_model_path"])
    model_checksum = checksum(model_path)
    torch.set_num_threads(settings["nprocs"])
    predictor = load_predict_unit(model_path, device=settings["uma_device"] or "cpu",
                                  inference_settings="single_point")
    atoms = read(output / "geometry.json", format="json")
    if settings["uma_task"] == "omol":
        atoms.info.update(charge=settings["charge"], spin=settings["multiplicity"])
    atoms.calc = FAIRChemCalculator(predictor, task_name=settings["uma_task"])
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("UMA did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("UMA checkpoint changed during the calculation.")
    (output / "uma-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "uma_version": version("fairchem-core"),
        "model_sha256": model_checksum,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
