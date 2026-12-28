"""Run the official AceFF-2.0 model in an isolated Python process."""

from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from tensornet.calculators import TensorNetCalculator
import torch

from _mace_common import checksum


MODEL_SHA256 = "877af6bf84cc69d6d5cbd377a61cfc19c45fb87a00583f7c867e2f9d244cc8fd"


def main(output: Path) -> None:
    settings = json.loads((output / "aceff-input.json").read_text())
    tensornet_version = version("acellera-tensornet")
    if tensornet_version != "2.0.0":
        raise RuntimeError("acellera-tensornet 2.0.0 is required.")
    model_path = Path(settings["aceff_model_path"])
    model_checksum = checksum(model_path)
    if model_checksum != MODEL_SHA256:
        raise RuntimeError("AceFF requires the official AceFF-2.0 checkpoint.")
    torch.set_num_threads(settings["nprocs"])
    atoms = read(output / "geometry.xyz", format="xyz")
    atoms.info["charge"] = settings["charge"]
    atoms.calc = TensorNetCalculator(str(model_path), device=settings["aceff_device"] or "cpu",
                                     remove_ref_energy=False)
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("AceFF did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("AceFF checkpoint changed during the calculation.")
    (output / "aceff-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "aceff_version": tensornet_version,
        "model_sha256": model_checksum,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
