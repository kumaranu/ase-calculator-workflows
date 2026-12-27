"""Run the ASE VASP calculator in a process with its own thread environment."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shlex
import sys

from ase.calculators.vasp import Vasp
from ase.calculators.vasp.create_input import read_potcar_numbers_of_electrons
from ase.config import cfg
from ase.io import read


def _valence_electrons(calc: Vasp, charge: int) -> float:
    if len(calc.ppp_list) != len(calc.symbol_count):
        raise ValueError("VASP pseudopotentials do not match the atom types.")
    valences = []
    for (symbol, count), filename in zip(calc.symbol_count, calc.ppp_list):
        path = Path(filename)
        if path.suffix == ".Z":
            raise ValueError(f"VASP pseudopotential must be uncompressed: {path}")
        try:
            with path.open() as file:
                entries = read_potcar_numbers_of_electrons(file)
        except (OSError, ValueError, IndexError) as exc:
            raise ValueError(f"Cannot read VASP pseudopotential: {path}") from exc
        if (len(entries) != 1 or entries[0][0] != symbol
                or not math.isfinite(entries[0][1]) or entries[0][1] <= 0):
            raise ValueError(f"VASP pseudopotential does not match {symbol}: {path}")
        valences.append(count * entries[0][1])
    return math.fsum(valences) - charge


def main(output: Path, executable: str) -> None:
    settings = json.loads((output / "vasp-input.json").read_text())
    atoms = read(output / "geometry.xyz")
    atoms.center(vacuum=settings["vasp_vacuum"])
    atoms.pbc = True
    unpaired = settings["multiplicity"] - 1
    spin: dict[str, int | list[float]] = {"ispin": 1}
    if unpaired:
        spin = {
            "ispin": 2,
            "nupdown": unpaired,
            "magmom": [unpaired / len(atoms)] * len(atoms),
            "lorbit": 11,
        }
    calc = Vasp(
        directory=str(output),
        command=f"{shlex.quote(executable)} 2>&1",
        txt="vasp.out",
        xc="PBE",
        setups=settings["vasp_setups"],
        encut=settings["vasp_cutoff"],
        kpts=(1, 1, 1),
        gamma=True,
        prec="Accurate",
        ediff=1e-6,
        nelm=100,
        nsw=0,
        ibrion=-1,
        ismear=0,
        sigma=0.05,
        isym=0,
        lwave=False,
        lcharg=False,
        **spin,
    )
    if "VASP_PP_VERSION" in cfg and "pp_version" not in calc.input_params:
        raise ValueError("The installed ASE version does not support VASP_PP_VERSION.")
    calc.initialize(atoms)
    valence = _valence_electrons(calc, settings["charge"])
    if not math.isfinite(valence) or not valence.is_integer() or valence <= 0:
        raise ValueError("VASP requires a positive integer number of valence electrons.")
    electrons = int(valence)
    if unpaired > electrons or (electrons - unpaired) % 2:
        raise ValueError("Charge and multiplicity are inconsistent with the VASP valence electrons.")
    calc.set(nelect=float(electrons))
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    outcar = output / "OUTCAR"
    log = outcar.read_text(errors="replace")
    version = calc.get_version()
    if not isinstance(version, str) or not version.startswith("6."):
        raise RuntimeError(f"VASP 6 is required; inspect {outcar}")
    if "General timing and accounting informations for this job" not in log:
        raise RuntimeError(f"VASP did not report normal termination; inspect {outcar}")
    if calc.converged is not True or "aborting loop because EDIFF is reached" not in log:
        raise RuntimeError(f"VASP did not report SCF convergence; inspect {outcar}")
    if not math.isfinite(energy):
        raise RuntimeError(f"VASP did not return a finite energy; inspect {outcar}")
    result = {
        "energy_ev": energy,
        "vasp_version": version,
        "valence_electrons": electrons,
        "pseudopotentials": [str(Path(path).absolute()) for path in calc.ppp_list],
    }
    (output / "vasp-result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
