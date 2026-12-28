"""Restricted Hartree-Fock interface to the archived LightAIMD program."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

from ase import Atoms
from ase.units import Hartree

from ._mace_common import checksum


_NUMBER = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"


def _basis_number(value: object, positive: bool = False) -> bool:
    if not isinstance(value, str) or not re.fullmatch(_NUMBER, value):
        return False
    number = float(value)
    return math.isfinite(number) and (not positive or number > 0)


def read_basis(atoms: Atoms, path: str) -> bytes:
    try:
        data = Path(path).read_bytes()
        basis = json.loads(data)
        if (not isinstance(basis, dict) or not isinstance(basis.get("name"), str)
                or basis["name"].lower() != "sto-3g"):
            raise ValueError("Expected a Basis Set Exchange STO-3G JSON file.")
        elements = basis["elements"]
        for number in set(atoms.numbers):
            entry = elements[str(number)]
            if not isinstance(entry, dict):
                raise ValueError("Invalid LightAIMD basis element.")
            shells = entry["electron_shells"]
            expected = [[0]] if number <= 2 else [[0], [0, 1]]
            if (not isinstance(shells, list) or entry.get("ecp_potentials")
                    or entry.get("ecp_electrons") or len(shells) != len(expected)):
                raise ValueError("Unsupported LightAIMD basis shells.")
            for shell, angular_momentum in zip(shells, expected):
                if (not isinstance(shell, dict) or shell.get("function_type") != "gto"
                        or shell["angular_momentum"] != angular_momentum
                        or any(type(value) is not int for value in shell["angular_momentum"])):
                    raise ValueError("Unsupported LightAIMD basis shells.")
                exponents = shell["exponents"]
                coefficients = shell["coefficients"]
                if (not isinstance(exponents, list) or not isinstance(coefficients, list)
                        or len(exponents) != 3 or len(coefficients) != len(angular_momentum)
                        or any(not isinstance(row, list) or len(row) != 3 for row in coefficients)):
                    raise ValueError("Unsupported LightAIMD basis contraction.")
                if (any(not _basis_number(x, positive=True) for x in exponents)
                        or any(not _basis_number(x) for row in coefficients for x in row)):
                    raise ValueError("Invalid LightAIMD basis numbers.")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("LightAIMD requires a valid STO-3G BSE JSON file covering every element.") from exc
    return data


def run_lightaimd(atoms: Atoms, output: Path, executable: Path, basis_path: str, charge: int) -> tuple[float, str, str]:
    basis = read_basis(atoms, basis_path)
    basis_sha256 = hashlib.sha256(basis).hexdigest()
    executable_sha256 = checksum(executable)
    (output / "lightaimd-basis.json").write_bytes(basis)
    with (output / "geometry.xyz").open("w") as geometry:
        geometry.write(f"{len(atoms)}\ncharge {charge} multiplicity 1 unit angstrom\n")
        for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions):
            geometry.write(f"{symbol} {position[0]:.17g} {position[1]:.17g} {position[2]:.17g}\n")
    log_path = output / "lightaimd.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), "--hf", "--mol", "geometry.xyz",
                            "--basis-set", "lightaimd-basis.json", "--diis-subspace-size", "1"],
                           cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"LightAIMD failed; inspect {log_path}") from exc
    if checksum(output / "lightaimd-basis.json") != basis_sha256 or checksum(executable) != executable_sha256:
        raise RuntimeError(f"LightAIMD executable or basis changed during the calculation; inspect {log_path}")
    text = log_path.read_text(errors="replace")
    steps = re.findall(rf"(?m)^\[[^\]\n]+\] Step\s+(\d+): energy:\s*({_NUMBER}), energy_diff:\s*({_NUMBER}), rmsd:\s*({_NUMBER})\s*$", text)
    if (not steps or len(re.findall(r"(?m)^Converged\.\s*$", text)) != 1
            or not re.search(r"(?m)^The whole program took [\d.]+ ms\s*$", text)):
        raise RuntimeError(f"LightAIMD did not report converged HF and normal completion; inspect {log_path}")
    last_step = int(steps[-1][0])
    energy, delta, rmsd = map(float, steps[-1][1:])
    last_line = re.escape(steps[-1][0])
    if (last_step < 1 or last_step >= 100 or not all(math.isfinite(x) for x in (energy, delta, rmsd))
            or not 0 <= delta < 1e-12 or not 0 <= rmsd < 1e-12
            or not re.search(rf"(?m)^\[[^\]\n]+\] Step\s+{last_line}:.*\nConverged\.\s*$", text)):
        raise RuntimeError(f"LightAIMD returned an invalid final HF iteration; inspect {log_path}")
    return energy * Hartree, basis_sha256, executable_sha256
