"""Run the pretrained ANI-2x ensemble in an isolated Python process."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
import torch
import torchani

from _model_state import model_fingerprint


def main(output: Path) -> None:
    settings = json.loads((output / "torchani-input.json").read_text())
    torch.set_num_threads(settings["nprocs"])
    model = torchani.models.ANI2x(periodic_table_index=True).to(
        settings["torchani_device"] or "cpu"
    ).double()
    fingerprint = model_fingerprint(model)
    atoms = read(output / "geometry.xyz")
    atoms.calc = model.ase()
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("TorchANI did not return a finite energy.")
    (output / "torchani-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "torchani_version": torchani.__version__,
        "model_sha256": fingerprint,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
