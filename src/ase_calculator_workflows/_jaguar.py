"""Run a restricted Hartree-Fock Jaguar single point."""

import math
import os
from pathlib import Path
import re
import subprocess

from ase import Atoms
from ase.io import write
from ase.units import Hartree


def _parse_output(text: str, electrons: int, charge: int, output: Path) -> tuple[float, str]:
    versions = re.findall(r"Jaguar version[ \t]+([\d.]+),[ \t]+release[ \t]+(\d+)", text)
    if len(versions) != 1:
        raise RuntimeError(f"Jaguar did not report one version; inspect {output}")

    def one(pattern: str, expected: str) -> bool:
        values = re.findall(pattern, text, flags=re.MULTILINE | re.IGNORECASE)
        return len(values) == 1 and values[0].lower() == expected.lower()

    if not (
        one(r"^[ \t]*basis set:[ \t]*(\S+)[ \t]*$", "sto-3g")
        and one(r"^[ \t]*net molecular charge:[ \t]*(-?\d+)[ \t]*$", str(charge))
        and one(r"^[ \t]*multiplicity:[ \t]*(\d+)[ \t]*$", "1")
        and one(r"^[ \t]*SCF type:[ \t]*(\S+)[ \t]*$", "HF")
        and one(r"^[ \t]*number of electrons\.+[ \t]*(\d+)[ \t]*$", str(electrons))
        and one(r"^[ \t]*number of alpha electrons\.+[ \t]*(\d+)[ \t]*$", str(electrons // 2))
        and one(r"^[ \t]*number of beta electrons\.+[ \t]*(\d+)[ \t]*$", str(electrons // 2))
        and one(r"^[ \t]*number of hamiltonians\.+[ \t]*(\d+)[ \t]*$", "1")
    ):
        raise RuntimeError(f"Jaguar reported unexpected calculation settings; inspect {output}")
    energy_limits = re.findall(r"(?m)^[ \t]*Energy \(econv\):[ \t]*(\S+)[ \t]*$", text)
    density_limits = re.findall(r"(?m)^[ \t]*RMS density \(dconv\):[ \t]*(\S+)[ \t]*$", text)
    final = list(re.finditer(
        r"(?m)^[ \t]*SCFE: SCF energy:[ \t]*HF[ \t]+(\S+)[ \t]+hartrees"
        r"[ \t]+iterations:[ \t]*(\d+)[ \t]*$", text
    ))
    completed = list(re.finditer(r"(?m)^Job calculation completed on[ \t]+[^\r\n]+$", text))
    if (len(energy_limits) != 1 or len(density_limits) != 1
            or len(final) != 1 or len(completed) != 1 or final[0].end() >= completed[0].start()
            or re.search(r"(?im)^[ \t]*(?:ERROR \d+:|Error: jaguar died|.*SCF.*failed to converge)", text)):
        raise RuntimeError(f"Jaguar did not report one completed SCF calculation; inspect {output}")
    rows = []
    try:
        energy_limit, density_limit = (float(value.replace("D", "E").replace("d", "e"))
                                       for value in (energy_limits[0], density_limits[0]))
        energy = float(final[0].group(1).replace("D", "E").replace("d", "e"))
        for line in text[:final[0].start()].splitlines():
            if not line.startswith("etot "):
                continue
            fields = line.split()
            if len(fields) not in (9, 10) or not fields[1].isdigit():
                raise ValueError("Invalid SCF row.")
            values = [float(value.replace("D", "E").replace("d", "e")) for value in fields[6:]]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Nonfinite SCF row.")
            rows.append((int(fields[1]), values))
    except ValueError as exc:
        raise RuntimeError(f"Jaguar reported invalid SCF data; inspect {output}") from exc
    if (not math.isfinite(energy) or not 0 < energy_limit <= 5e-5
            or not 0 < density_limit <= 1e-4 or len(rows) < 2
            or [row[0] for row in rows] != list(range(1, len(rows) + 1))
            or len(rows[-1][1]) != 4 or len(rows[-2][1]) < 3
            or int(final[0].group(2)) != rows[-1][0]
            or rows[-1][1][-2] < 0 or rows[-2][1][-2] < 0
            or rows[-1][1][-2] > density_limit or rows[-2][1][-2] > density_limit
            or abs(rows[-1][1][1]) > energy_limit
            or abs(rows[-1][1][0] - rows[-2][1][0]) > energy_limit + 1e-10
            or abs(rows[-1][1][0] - energy) > 1e-8):
        raise RuntimeError(f"Jaguar did not report a converged SCF energy; inspect {output}")
    return energy * Hartree, ".".join(versions[0])


def run_jaguar(atoms: Atoms, output: Path, executable: Path, charge: int) -> tuple[float, str]:
    write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    geometry = "\n".join(
        f"{atom.symbol}{index} " + " ".join(f"{coordinate:.16g}" for coordinate in atom.position)
        for index, atom in enumerate(atoms, 1)
    )
    (output / "calculation.in").write_text(
        "&gen\nbasis=sto-3g\ndftname=HF\nigeopt=0\nifreq=0\nisymm=0\n"
        f"molchg={charge}\nmultip=1\n&\n&zmat\n{geometry}\n&\n"
    )
    launcher_log = output / "jaguar-launcher.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with launcher_log.open("w") as log:
        try:
            subprocess.run([str(executable), "run", "-WAIT", "-HOST", "localhost",
                            "-PARALLEL", "1", "calculation.in"],
                           cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Jaguar failed; inspect {launcher_log}") from exc
    result_path = output / "calculation.out"
    try:
        text = result_path.read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError(f"Jaguar did not produce output; inspect {launcher_log}") from exc
    return _parse_output(text, int(atoms.numbers.sum()) - charge, charge, result_path)
