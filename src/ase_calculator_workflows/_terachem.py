"""Run a restricted Hartree-Fock TeraChem single point."""

import math
import os
from pathlib import Path
import re
import subprocess

from ase import Atoms
from ase.io import write
from ase.units import Hartree


def _parse_output(text: str, electrons: int, charge: int, log_path: Path) -> tuple[float, str]:
    versions = re.findall(r"(?m)^\s*\*\s*TeraChem\s+v([0-9][\w.+-]*)\s*\*", text)
    if len(versions) != 1:
        raise RuntimeError(f"TeraChem did not report one version; inspect {log_path}")

    def one(pattern: str, expected: str) -> bool:
        values = re.findall(pattern, text, flags=re.MULTILINE | re.IGNORECASE)
        return len(values) == 1 and values[0].lower() == expected.lower()

    if not (
        one(r"^[ \t]*Method:[ \t]*(Hartree-Fock)[ \t]*$", "Hartree-Fock")
        and one(r"^[ \t]*Wavefunction:[ \t]*(RESTRICTED)[ \t]*$", "RESTRICTED")
        and one(r"^[ \t]*Basis set:[ \t]*(\S+)[ \t]*$", "sto-3g")
        and one(r"^[ \t]*Total charge:[ \t]*(-?\d+)[ \t]*$", str(charge))
        and one(r"^[ \t]*Total electrons:[ \t]*(\d+)\b[^\r\n]*$", str(electrons))
        and one(r"^[ \t]*Number electrons modeled by ECPs:[ \t]*(\d+)[ \t]*$", "0")
    ):
        raise RuntimeError(f"TeraChem reported unexpected calculation settings; inspect {log_path}")
    headers = list(re.finditer(
        r"(?m)^[ \t]*Iter[ \t]+DIIS Error[ \t]+Energy change[ \t]+Energy[ \t]+Time\(s\)[ \t]*$", text
    ))
    finals = list(re.finditer(r"(?m)^[ \t]*FINAL ENERGY:[ \t]*(\S+)[ \t]+a\.u\.[ \t]*$", text))
    endings = list(re.finditer(r"(?m)^[ \t]*Job finished:[^\r\n]*$", text))
    if (len(headers) != 1 or len(finals) != 1 or len(endings) != 1
            or not headers[0].end() < finals[0].start() < endings[0].start()):
        raise RuntimeError(f"TeraChem did not report one completed SCF calculation; inspect {log_path}")
    rows = []
    for line in text[headers[0].end():finals[0].start()].splitlines():
        if not re.match(r"^\s*\d", line):
            continue
        fields = line.split()
        if len(fields) != 5 or not fields[0].isdigit():
            raise RuntimeError(f"TeraChem reported invalid SCF data; inspect {log_path}")
        try:
            values = [float(value.replace("D", "E").replace("d", "e")) for value in fields[1:]]
        except ValueError as exc:
            raise RuntimeError(f"TeraChem reported invalid SCF data; inspect {log_path}") from exc
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f"TeraChem reported invalid SCF data; inspect {log_path}")
        rows.append((int(fields[0]), *values))
    try:
        energy = float(finals[0].group(1).replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise RuntimeError(f"TeraChem reported an invalid energy; inspect {log_path}") from exc
    if (not rows or [row[0] for row in rows] != list(range(1, len(rows) + 1))
            or not math.isfinite(energy) or not 0 <= rows[-1][1] <= 1e-6
            or abs(rows[-1][3] - energy) > 1e-8):
        raise RuntimeError(f"TeraChem did not report a converged SCF energy; inspect {log_path}")
    return energy * Hartree, versions[0]


def run_terachem(
    atoms: Atoms, output: Path, executable: Path, charge: int
) -> tuple[float, str]:
    write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    (output / "terachem.in").write_text(
        "coordinates geometry.xyz\nunits angstrom\n"
        f"charge {charge}\nspinmult 1\nmethod rhf\nbasis sto-3g\n"
        "run energy\ngpus 1\nprecision double\nconvthre 1.0e-6\nend\n"
    )
    log_path = output / "terachem.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), "terachem.in"], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"TeraChem failed; inspect {log_path}") from exc
    return _parse_output(log_path.read_text(errors="replace"),
                         int(atoms.numbers.sum()) - charge, charge, log_path)
