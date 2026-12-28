"""Evaluate a geometry using the Matlantis PFP client."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read


def main(output: Path) -> None:
    settings = json.loads((output / "matlantis-input.json").read_text())
    if settings["matlantis_allow_remote"] is not True:
        raise ValueError("Matlantis remote access has not been authorized.")
    import pfp_api_client
    from pfp_api_client.pfp.calculators.ase_calculator import ASECalculator
    from pfp_api_client.pfp.estimator import Estimator, EstimatorCalcMode

    client_version = pfp_api_client.__version__
    if not isinstance(client_version, str) or not client_version.strip():
        raise RuntimeError("Matlantis client did not report its version.")
    atoms = read(output / "geometry.json", format="json")
    estimator = Estimator(calc_mode=EstimatorCalcMode.PBE,
                          model_version=settings["matlantis_model_version"])
    atoms.calc = ASECalculator(estimator)
    energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise RuntimeError("Matlantis did not return a finite energy.")
    (output / "matlantis-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "matlantis_version": client_version,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
