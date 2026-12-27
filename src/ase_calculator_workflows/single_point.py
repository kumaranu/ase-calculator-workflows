"""Run single-point electronic-structure calculations with ASE geometries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import TypedDict

import numpy as np
from ase import Atoms
from ase.calculators.gaussian import Gaussian
from ase.calculators.nwchem import NWChem
from ase.calculators.orca import ORCA, OrcaProfile
from ase.io import read, write


@dataclass(frozen=True)
class SinglePointConfig:
    engine: str
    method: str
    basis: str
    charge: int
    multiplicity: int
    executable: str
    nprocs: int = 1


@dataclass(frozen=True)
class SinglePointResult:
    energy_ev: float
    output_dir: Path
    metadata: Path


class _PythonEngineResult(TypedDict):
    energy_ev: float
    ase_version: str
    engine_version: str


def read_geometry(path: str | Path) -> Atoms:
    """Read exactly one geometry in an ASE-supported format."""
    images = read(str(path), index=":")
    if len(images) != 1:
        raise ValueError("The input must contain exactly one geometry.")
    return images[0]


def _validate(atoms: Atoms, config: SinglePointConfig) -> Path:
    if config.engine not in ("gaussian", "orca", "nwchem", "psi4", "pyscf"):
        raise ValueError("Engine must be 'gaussian', 'orca', 'nwchem', 'psi4', or 'pyscf'.")
    for name in ("method", "basis"):
        value = getattr(config, name)
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9+*(),._-]*", value):
            raise ValueError(f"{name} must be a single method or basis-set token.")
    for name in ("charge", "multiplicity", "nprocs"):
        if type(getattr(config, name)) is not int:
            raise ValueError(f"{name} must be an integer.")
    if config.multiplicity < 1 or config.nprocs < 1:
        raise ValueError("Multiplicity and nprocs must be positive.")
    if config.engine == "nwchem":
        if config.nprocs != 1:
            raise ValueError("NWChem currently supports only nprocs=1.")
        if config.method.upper() not in ("HF", "PBE", "B3LYP"):
            raise ValueError("NWChem method must be HF, PBE, or B3LYP.")
    if config.engine == "pyscf" and config.method.upper() not in ("HF", "PBE", "B3LYP"):
        raise ValueError("PySCF method must be HF, PBE, or B3LYP.")
    if len(atoms) == 0 or np.any(atoms.numbers <= 0):
        raise ValueError("A geometry with real atoms is required.")
    if atoms.pbc.any() or atoms.constraints:
        raise ValueError("Only non-periodic, unconstrained geometries are supported.")
    if not np.isfinite(atoms.positions).all():
        raise ValueError("Atomic coordinates must be finite.")
    electrons = int(atoms.numbers.sum()) - config.charge
    unpaired = config.multiplicity - 1
    if electrons < 0 or unpaired > electrons or (electrons - unpaired) % 2:
        raise ValueError("Charge and multiplicity are inconsistent with the electron count.")
    executable = shutil.which(config.executable)
    if executable is None:
        raise FileNotFoundError(f"Executable not found or not executable: {config.executable}")
    if config.engine in ("psi4", "pyscf"):
        return Path(executable).absolute()
    return Path(executable).resolve()


def _run_python_engine(
    atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path
) -> _PythonEngineResult:
    engine = config.engine
    write(output / "geometry.xyz", atoms, format="xyz")
    (output / f"{engine}-input.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    worker = Path(__file__).resolve().with_name(f"_{engine}_worker.py")
    worker_log = output / f"{engine}-worker.log"
    with worker_log.open("w") as log:
        try:
            subprocess.run(
                [str(executable), str(worker), str(output)],
                cwd=output,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            engine_name = "Psi4" if engine == "psi4" else "PySCF"
            raise RuntimeError(f"{engine_name} worker failed; inspect {worker_log}") from exc
    result = json.loads((output / f"{engine}-result.json").read_text())
    return {
        "energy_ev": result["energy_ev"],
        "ase_version": result["ase_version"],
        "engine_version": result[f"{engine}_version"],
    }


def run_single_point(
    atoms: Atoms, output_dir: str | Path, config: SinglePointConfig
) -> SinglePointResult:
    """Calculate an energy in eV; input atoms are not modified."""
    executable = _validate(atoms, config)
    output = Path(output_dir).resolve()
    if config.engine == "nwchem" and not re.fullmatch(r"[A-Za-z0-9_./-]+", str(output)):
        raise ValueError("NWChem output paths may contain only letters, digits, '/', '.', '_' and '-'.")
    output.mkdir(parents=True, exist_ok=False)
    work = atoms.copy()
    python_result = None
    if config.engine in ("psi4", "pyscf"):
        python_result = _run_python_engine(work, output, config, executable)
        energy = float(python_result["energy_ev"])
        log = output / ("calculation.dat" if config.engine == "psi4" else "pyscf.log")
    else:
        if config.engine == "gaussian":
            calc = Gaussian(
                label="calculation",
                directory=str(output),
                command=f"{shlex.quote(str(executable))} < calculation.com > calculation.log",
                method=config.method,
                basis=config.basis,
                charge=config.charge,
                mult=config.multiplicity,
                nprocshared=config.nprocs,
            )
            log = output / "calculation.log"
            termination = "Normal termination of Gaussian"
        elif config.engine == "orca":
            calc = ORCA(
                profile=OrcaProfile(command=shlex.quote(str(executable))),
                directory=output,
                charge=config.charge,
                mult=config.multiplicity,
                orcasimpleinput=f"{config.method} {config.basis}",
                orcablocks=f"%pal nprocs {config.nprocs} end",
            )
            log = output / "orca.out"
            termination = "ORCA TERMINATED NORMALLY"
        else:
            method = config.method.upper()
            if method == "HF":
                theory = {"theory": "scf", "scf": {
                    "nopen": config.multiplicity - 1,
                    "uhf" if config.multiplicity > 1 else "rhf": None,
                }}
            else:
                dft: dict[str, int | None] = {"mult": config.multiplicity}
                if config.multiplicity > 1:
                    dft["odft"] = None
                theory = {"theory": "dft", "xc": method.lower(), "dft": dft}
            calc = NWChem(
                label="calculation",
                directory=str(output),
                command=f"{shlex.quote(str(executable))} calculation.nwi > calculation.nwo",
                basis=config.basis,
                charge=config.charge,
                **theory,
            )
            log = output / "calculation.nwo"
            termination = "Total times  cpu:"
        work.calc = calc
        energy = float(work.get_potential_energy())
        log_text = log.read_text(errors="replace")
        if termination not in log_text:
            raise RuntimeError(f"{config.engine} did not report normal termination; inspect {log}")
    if not math.isfinite(energy):
        raise RuntimeError(f"{config.engine} did not return a finite energy; inspect {log}")
    if python_result is None:
        write(output / "geometry.xyz", atoms, format="xyz")
    metadata = output / "metadata.json"
    metadata_data = {
        "energy_ev": energy,
        "settings": asdict(config),
        "resolved_executable": str(executable),
        "ase_version": python_result["ase_version"] if python_result is not None else version("ase"),
    }
    if python_result is not None:
        metadata_data[f"{config.engine}_version"] = python_result["engine_version"]
    metadata.write_text(json.dumps(metadata_data, indent=2, allow_nan=False) + "\n")
    return SinglePointResult(energy, output, metadata)
