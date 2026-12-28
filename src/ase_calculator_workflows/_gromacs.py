"""Experimental GROMACS single-frame rerun support."""

import hashlib
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from ase import Atoms
from ase.io import write
from ase.units import kJ, mol


def _run(command: list[str], output: Path, log_name: str, stdin: str = "") -> str:
    log_path = output / log_name
    with log_path.open("w") as log:
        try:
            subprocess.run(command, cwd=output, input=stdin, text=True, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"GROMACS failed; inspect {log_path}") from exc
    return log_path.read_text(errors="replace")


def _check_topology(text: str, count: int) -> None:
    counts = re.findall(r"(?m)^\s*natoms\s*=\s*(\d+)\s*$", text)
    if len(counts) != 1 or int(counts[0]) != count:
        raise ValueError("GROMACS topology particle count does not match the geometry.")
    pbc = re.findall(r"(?m)^\s*pbc\s*=\s*(\S+)\s*$", text)
    if pbc != ["xyz"]:
        raise ValueError("GROMACS requires a fully periodic xyz topology.")
    types = re.findall(r"\bptype=\s*(\w+)", text)
    if not types or any(kind != "Atom" for kind in types):
        raise ValueError("GROMACS topology must contain only real particles; virtual sites are unsupported.")
    posres = re.findall(r"(?m)^\s*#posres_x[AB]\s*=\s*(\d+)\s*$", text)
    if not posres or any(int(n) for n in posres):
        raise ValueError("GROMACS position restraints are unsupported.")
    for field in ("pull", "awh", "rotation", "interactiveMD", "QMMM"):
        values = re.findall(rf"(?m)^\s*{field}\s*=\s*(\S+)\s*$", text)
        if values != ["false"]:
            raise ValueError(f"GROMACS requires {field} to be disabled.")
    free_energy = re.findall(r"(?m)^\s*free-energy\s*=\s*(\S+)\s*$", text)
    if free_energy != ["no"]:
        raise ValueError("GROMACS free-energy calculations are unsupported.")
    if re.search(r"(?m)^\s*active\s*=\s*true\s*$", text):
        raise ValueError("GROMACS active applied-force modules are unsupported.")
    fields = re.findall(r"(?m)^\s*E0\s*=\s*(\S+)\s*$", text)
    if fields and any(float(value) != 0 for value in fields):
        raise ValueError("GROMACS electric fields are unsupported.")


def _write_frame(atoms: Atoms, path: Path) -> None:
    # G96 uses nanometres and the same nine box entries as the GRO format.
    cell = np.asarray(atoms.cell) / 10
    entries = cell.ravel()[[0, 4, 8, 1, 2, 3, 5, 6, 7]]
    coordinates = atoms.positions / 10
    values = np.concatenate((coordinates.ravel(), entries))
    if not np.isfinite(values).all() or any(len(f"{value:15.9f}") != 15 for value in values):
        raise ValueError("GROMACS geometry exceeds the G96 coordinate format.")
    lines = ["TITLE", "ASE single-point geometry", "END", "POSITIONRED"]
    lines.extend("".join(f"{value:15.9f}" for value in row) for row in coordinates)
    lines.extend(("END", "BOX", "".join(f"{value:15.9f}" for value in entries), "END"))
    path.write_text("\n".join(lines) + "\n")


def run_gromacs(atoms: Atoms, output: Path, executable: Path,
                tpr_path: str, nprocs: int) -> tuple[float, str, str]:
    source = Path(tpr_path).resolve()
    tpr = source.read_bytes()
    digest = hashlib.sha256(tpr).hexdigest()
    (output / "system.tpr").write_bytes(tpr)
    write(output / "geometry.json", atoms, format="json")
    _write_frame(atoms, output / "frame.g96")
    program = str(executable)
    version_text = _run([program, "--version"], output, "gromacs-version.log")
    versions = re.findall(r"(?m)^GROMACS version:\s*(\S+)\s*$", version_text)
    if len(versions) != 1:
        raise RuntimeError("GROMACS version was not reported; inspect gromacs-version.log.")
    dump = _run([program, "dump", "-s", "system.tpr"], output, "gromacs-dump.log")
    _check_topology(dump, len(atoms))
    mpi = re.findall(r"(?m)^MPI library:\s*(\S+)\s*$", version_text)
    if len(mpi) != 1:
        raise RuntimeError("GROMACS MPI configuration was not reported; inspect gromacs-version.log.")
    command = [program, "mdrun", "-s", "system.tpr", "-rerun", "frame.g96",
               "-deffnm", "rerun", "-ntomp", str(nprocs), "-pin", "off"]
    if mpi[0] == "thread_mpi":
        command.extend(("-ntmpi", "1"))
    _run(command,
         output, "gromacs-mdrun.log")
    try:
        completed = "Finished mdrun" in (output / "rerun.log").read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError("GROMACS did not produce its run log; inspect gromacs-mdrun.log.") from exc
    if not completed:
        raise RuntimeError("GROMACS did not report completion; inspect rerun.log.")
    _run([program, "energy", "-f", "rerun.edr", "-o", "potential.xvg",
          "-xvg", "none", "-dp"], output, "gromacs-energy.log", "Potential\n0\n")
    try:
        rows = [line.split() for line in (output / "potential.xvg").read_text().splitlines()
                if line.strip() and not line.lstrip().startswith(("#", "@"))]
        if len(rows) != 1 or len(rows[0]) != 2:
            raise ValueError("Expected one potential energy.")
        time, energy = map(float, rows[0])
        if not math.isfinite(time) or not math.isfinite(energy):
            raise ValueError("Non-finite energy data.")
    except (OSError, ValueError) as exc:
        raise RuntimeError("GROMACS did not produce one finite potential energy; inspect gromacs-energy.log.") from exc
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError("GROMACS topology changed during the calculation.")
    return energy * kJ / mol, versions[0], digest
