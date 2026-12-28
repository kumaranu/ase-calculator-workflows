"""Evaluate a serialized OpenMM System in an isolated Python process."""

import hashlib
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from ase.units import kJ, mol
import openmm
from openmm import unit


def main(output: Path) -> None:
    settings = json.loads((output / "openmm-input.json").read_text())
    system_bytes = Path(settings["openmm_system_path"]).read_bytes()
    system = openmm.XmlSerializer.deserialize(system_bytes.decode("utf-8"))
    if not isinstance(system, openmm.System):
        raise ValueError("The OpenMM XML must contain a System.")
    atoms = read(output / "geometry.json", format="json")
    if system.getNumParticles() != len(atoms):
        raise ValueError("OpenMM System particle count does not match the geometry.")
    if any(system.isVirtualSite(index) for index in range(len(atoms))):
        raise ValueError("OpenMM virtual sites are not supported.")
    if bool(atoms.pbc.all()) != system.usesPeriodicBoundaryConditions():
        raise ValueError("OpenMM System and geometry periodic boundaries do not match.")

    platform_name = settings["openmm_platform"] or "CPU"
    platform = openmm.Platform.getPlatformByName(platform_name)
    properties = {"Threads": str(settings["nprocs"])} if platform_name == "CPU" else {}
    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    context = openmm.Context(system, integrator, platform, properties)
    if atoms.pbc.all():
        vectors = [openmm.Vec3(*vector) * unit.angstrom for vector in atoms.cell.array]
        context.setPeriodicBoxVectors(*vectors)
    context.setPositions(unit.Quantity(atoms.positions, unit.angstrom))
    energy = context.getState(getEnergy=True).getPotentialEnergy()
    energy_ev = float(energy.value_in_unit(unit.kilojoules_per_mole)) * kJ / mol
    if not math.isfinite(energy_ev):
        raise RuntimeError("OpenMM did not return a finite energy.")
    (output / "openmm-result.json").write_text(json.dumps({
        "energy_ev": energy_ev,
        "ase_version": ase.__version__,
        "openmm_version": openmm.__version__,
        "model_sha256": hashlib.sha256(system_bytes).hexdigest(),
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
