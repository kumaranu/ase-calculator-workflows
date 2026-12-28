"""Run the pretrained CHGNet crystal model in an isolated Python process."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
import chgnet
from chgnet.model.dynamics import CHGNetCalculator
from chgnet.model.model import CHGNet
import torch

from _model_state import model_fingerprint


def main(output: Path) -> None:
    settings = json.loads((output / "chgnet-input.json").read_text())
    device = settings["chgnet_device"] or "cpu"
    torch.set_num_threads(settings["nprocs"])
    model = CHGNet.load(model_name="0.3.0", use_device=device, verbose=False)
    if model.version != "0.3.0":
        raise RuntimeError(f"Unexpected CHGNet model version: {model.version!r}")
    fingerprint = model_fingerprint(model)
    atoms = read(output / "geometry.json", format="json")
    atoms.calc = CHGNetCalculator(model=model, use_device=device, on_isolated_atoms="error")
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("CHGNet did not return a finite energy.")
    (output / "chgnet-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "chgnet_version": chgnet.__version__,
        "model_sha256": fingerprint,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
