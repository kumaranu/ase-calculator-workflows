"""Run an InstaDeep MLIP ViSNet model in an isolated Python process."""

from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from mlip.models import Visnet
from mlip.models.model_io import load_model_from_zip
from mlip.simulation.ase.mlip_ase_calculator import MLIPForceFieldASECalculator

from _mace_common import checksum


def main(output: Path) -> None:
    settings = json.loads((output / "mlip-input.json").read_text())
    mlip_version = version("mlip")
    if mlip_version != "0.2.6":
        raise RuntimeError("mlip 0.2.6 is required.")
    model_path = Path(settings["mlip_model_path"])
    model_checksum = checksum(model_path)
    force_field = load_model_from_zip(Visnet, model_path)
    atoms = read(output / "geometry.xyz", format="xyz")
    atoms.info["charge"] = 0
    atoms.info["spin_multiplicity"] = 1
    atoms.calc = MLIPForceFieldASECalculator(
        atoms=atoms, edge_capacity_multiplier=1.25, force_field=force_field
    )
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("MLIP did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("MLIP model archive changed during the calculation.")
    (output / "mlip-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "mlip_version": mlip_version,
        "model_sha256": model_checksum,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
