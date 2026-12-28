"""Evaluate a molecule with the AMS ADF engine via PLAMS."""

import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from ase.units import Hartree


def main(output: Path) -> None:
    from scm.plams import AMSJob, Atom, Molecule, Settings, init

    config = json.loads((output / "adf-input.json").read_text())
    atoms = read(output / "geometry.xyz", format="xyz")
    molecule = Molecule()
    for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions):
        molecule.add_atom(Atom(symbol=symbol, coords=tuple(position)))
    molecule.properties.charge = config["charge"]

    settings = Settings()
    settings.input.ams.Task = "SinglePoint"
    settings.input.adf.XC.GGA = "PBE"
    settings.input.adf.Basis.Type = "TZP"
    settings.input.adf.Basis.Core = "None"
    settings.input.adf.Relativity.Level = "Scalar"
    settings.input.adf.Relativity.Formalism = "ZORA"
    settings.input.adf.SCF.Converge = "1e-6 1e-6"
    settings.runscript.nproc = config["nprocs"]

    init(path=str(output), folder="adf-plams")
    result = AMSJob(name="singlepoint", molecule=molecule, settings=settings).run()
    if not result.ok():
        raise RuntimeError("AMS/ADF job did not finish successfully.")
    for file in ("ams", "engine"):
        status = result.readrkf("General", "termination status", file=file)
        if not isinstance(status, str) or status.strip() != "NORMAL TERMINATION":
            raise RuntimeError(f"AMS/ADF {file} did not terminate without warnings: {status!r}")
    version = result.readrkf("General", "release", file="engine")
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError("ADF did not report its version.")
    energy = float(result.get_energy()) * Hartree
    if not math.isfinite(energy):
        raise RuntimeError("ADF did not return a finite energy.")
    (output / "adf-result.json").write_text(json.dumps({
        "energy_ev": energy,
        "ase_version": ase.__version__,
        "adf_version": version.strip(),
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
