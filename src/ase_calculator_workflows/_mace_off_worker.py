"""Run a local MACE-OFF checkpoint in an isolated Python process."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
import mace
from mace.calculators import mace_off
import torch

from _mace_common import checksum


def main(output: Path) -> None:
    settings = json.loads((output / "mace_off-input.json").read_text())
    model_path = Path(settings["mace_model_path"])
    model_checksum = checksum(model_path)
    torch.set_num_threads(settings["nprocs"])
    atoms = read(output / "geometry.xyz")
    atoms.calc = mace_off(model=model_path, device=settings["mace_device"] or "cpu",
                          default_dtype="float64")
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("MACE-OFF did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("MACE-OFF checkpoint changed during the calculation.")
    (output / "mace_off-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "mace_off_version": mace.__version__,
        "model_sha256": model_checksum,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
