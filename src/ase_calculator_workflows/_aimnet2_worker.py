"""Run an official AIMNet2 wB97M-D3 model in an isolated Python process."""

import json
import math
from importlib.metadata import version
from pathlib import Path
import sys

import ase
from ase.io import read
from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator
from packaging.version import Version
import torch

from _mace_common import checksum


MODEL_CHECKSUMS = {
    "f0f7c054539ad3261bd36f9b11c56d12f87cb723e25bea7521755bbd3ec24e28",
    "0505ec73a1759bd1d9885fa5f396c79f2a0cc93d20c62ea388e92b30e9351432",
    "a8c1ea27bd07e1bb1a5942f93cb7285cc7308c2a26fa4e1f82b7b5302feb7bfa",
    "0c5f26b9de15c72a9ccb1d411b3b7814816bb06cca46f784dccd1f5efb2c334b",
}


def main(output: Path) -> None:
    settings = json.loads((output / "aimnet2-input.json").read_text())
    aimnet_version = version("aimnet")
    if not Version("0.2.6") <= Version(aimnet_version) < Version("0.3"):
        raise RuntimeError("AIMNet 0.2.6 through 0.2.x is required.")
    model_path = Path(settings["aimnet2_model_path"])
    model_checksum = checksum(model_path)
    if model_checksum not in MODEL_CHECKSUMS:
        raise RuntimeError("AIMNet2 requires an official wB97M-D3 model member 0-3.")
    torch.set_num_threads(settings["nprocs"])
    atoms = read(output / "geometry.xyz", format="xyz")
    base = AIMNet2Calculator(str(model_path), device=settings["aimnet2_device"] or "cpu")
    atoms.calc = AIMNet2ASE(base, charge=settings["charge"], mult=settings["multiplicity"])
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("AIMNet2 did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("AIMNet2 model changed during the calculation.")
    (output / "aimnet2-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "aimnet2_version": aimnet_version,
        "model_sha256": model_checksum,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
