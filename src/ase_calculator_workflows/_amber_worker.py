"""Evaluate an AMBER topology with the isolated sander Python API."""

import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from ase.units import kcal, mol
import numpy as np
import parmed
from parmed.amber import AmberParm
from parmed.topologyobjects import ExtraPoint
import sander


def main(output: Path) -> None:
    settings = json.loads((output / "amber-input.json").read_text())
    source = Path(settings["amber_topology_path"])
    topology_bytes = source.read_bytes()
    digest = hashlib.sha256(topology_bytes).hexdigest()
    snapshot = output / "amber-system.prmtop"
    snapshot.write_bytes(topology_bytes)
    topology = parmed.load_file(str(snapshot))
    if type(topology) is not AmberParm:
        raise ValueError("AMBER requires a standard AMBER topology, not a CHAMBER or AMOEBA topology.")
    if topology.box is not None:
        raise ValueError("AMBER currently requires a nonperiodic topology.")
    atoms = read(output / "geometry.xyz", format="xyz")
    if len(topology.atoms) != len(atoms):
        raise ValueError("AMBER topology particle count does not match the geometry.")
    if any(isinstance(atom, ExtraPoint) or atom.mass <= 0 for atom in topology.atoms):
        raise ValueError("AMBER virtual sites and massless particles are not supported.")
    atomic_numbers = topology.parm_data.get("ATOMIC_NUMBER")
    if atomic_numbers is not None and (len(atomic_numbers) != len(atoms) or any(
        number > 0 and number != expected
        for number, expected in zip(atomic_numbers, atoms.numbers)
    )):
        raise ValueError("AMBER topology element order does not match the geometry.")
    options = sander.gas_input()
    if options.igb != 6 or options.ntb != 0 or options.gbsa != 0:
        raise ValueError("Unsupported sander gas-phase defaults.")
    options.cut = 1000.0
    with sander.setup(str(snapshot), np.asarray(atoms.positions), None, options):
        energy, _ = sander.energy_forces()
        energy_ev = float(energy.tot) * kcal / mol
    if not math.isfinite(energy_ev):
        raise RuntimeError("AMBER did not return a finite energy.")
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError("AMBER topology changed during the calculation.")
    (output / "amber-result.json").write_text(json.dumps({
        "energy_ev": energy_ev,
        "ase_version": ase.__version__,
        "amber_version": version("sander"),
        "model_sha256": digest,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
