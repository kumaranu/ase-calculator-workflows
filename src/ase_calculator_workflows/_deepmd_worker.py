"""Run a local DeePMD-kit potential in an isolated Python process."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
import deepmd
from deepmd.calculator import DP
from packaging.version import Version

from _mace_common import checksum


def main(output: Path) -> None:
    settings = json.loads((output / "deepmd-input.json").read_text())
    if not Version("3.2.1") <= Version(deepmd.__version__) < Version("3.3"):
        raise RuntimeError("DeePMD-kit 3.2.1 through 3.2.x is required.")
    model_path = Path(settings["deepmd_model_path"])
    model_checksum = checksum(model_path)
    atoms = read(output / "geometry.json", format="json")
    calculator = DP(model=str(model_path))
    model = calculator.dp
    if (model.get_dim_fparam() or model.get_dim_aparam() or model.has_chg_spin_ebd()
            or model.has_spin or model.get_ntypes_spin() or model.has_efield):
        raise RuntimeError("DeePMD-kit models requiring additional state inputs are not supported.")
    types = model.get_type_map()
    if (len(types) != model.get_ntypes() or len(set(types)) != len(types)
            or not set(atoms.get_chemical_symbols()).issubset(types)):
        raise RuntimeError("DeePMD-kit model type map must uniquely identify all input elements.")
    atoms.calc = calculator
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("DeePMD-kit did not return a finite energy.")
    if checksum(model_path) != model_checksum:
        raise RuntimeError("DeePMD-kit model changed during the calculation.")
    (output / "deepmd-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "deepmd_version": deepmd.__version__,
        "model_sha256": model_checksum,
        "model_type_map": types,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
