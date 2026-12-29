"""QuantumATK worker, executed by atkpython."""

import json
import math
from pathlib import Path
import sys

from ATKVersion import Version
from NanoLanguage import (
    Angstrom, Carbon, eV, GGA, GGABasis, Hydrogen, LCAOCalculator,
    MoleculeConfiguration, nlprint, Oxygen, TotalEnergy,
)


def main(output: Path) -> None:
    data = json.loads((output / "quantumatk-input.json").read_text())
    symbols = data["symbols"]
    periodic_table = {"H": Hydrogen, "C": Carbon, "O": Oxygen}
    elements = [periodic_table[symbol] for symbol in symbols]
    basis_names = {"H": "Hydrogen", "C": "Carbon", "O": "Oxygen"}
    basis = [getattr(GGABasis, basis_names[symbol] + "_DoubleZetaPolarized")
             for symbol in sorted(set(symbols))]
    configuration = MoleculeConfiguration(
        elements=elements,
        cartesian_coordinates=data["positions_angstrom"] * Angstrom,
    )
    configuration.setCalculator(LCAOCalculator(basis_set=basis, exchange_correlation=GGA.PBE))
    nlprint(configuration)
    configuration.update()
    if not configuration.calculator().isConverged():
        raise RuntimeError("QuantumATK SCF did not converge.")
    energy = float(TotalEnergy(configuration).evaluate().inUnitsOf(eV))
    version = Version.version()
    if not math.isfinite(energy):
        raise RuntimeError("QuantumATK did not return a finite energy.")
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError("QuantumATK did not report its version.")
    (output / "quantumatk-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "quantumatk_version": version.strip(),
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
