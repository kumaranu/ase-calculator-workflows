"""Run a local MatGL M3GNet potential in an isolated Python process."""

import hashlib
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
import matgl
from matgl.apps.pes import Potential
from matgl.ext.ase import PESCalculator
from matgl.models import M3GNet
from packaging.version import Version
import torch

from _mace_common import checksum


def model_files(directory: Path) -> dict[str, str]:
    return {name: checksum(directory / name) for name in ("model.json", "model.pt", "state.pt")}


def main(output: Path) -> None:
    settings = json.loads((output / "matgl-input.json").read_text())
    if Version(matgl.__version__) < Version("4.1"):
        raise RuntimeError("MatGL 4.1 or later is required for the corrected M3GNet implementation.")
    directory = Path(settings["matgl_model_dir"])
    hashes = model_files(directory)
    torch.set_num_threads(settings["nprocs"])
    potential = matgl.load_model(str(directory))
    if not isinstance(potential, Potential) or not isinstance(potential.model, M3GNet):
        raise RuntimeError("MatGL requires a potential containing an M3GNet model.")
    potential = potential.to(settings["matgl_device"] or "cpu").eval()
    atoms = read(output / "geometry.json", format="json")
    atoms.calc = PESCalculator(potential, stress_unit="eV/A3")
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("MatGL did not return a finite energy.")
    if model_files(directory) != hashes:
        raise RuntimeError("MatGL model files changed during the calculation.")
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (output / "matgl-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "matgl_version": matgl.__version__,
        "model_sha256": fingerprint,
        "model_files_sha256": hashes,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
