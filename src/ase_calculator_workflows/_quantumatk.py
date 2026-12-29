"""Launch a QuantumATK molecular single point."""

import json
import math
import os
from pathlib import Path
import subprocess

from ase import Atoms
from ase.io import write


def run_quantumatk(atoms: Atoms, output: Path, executable: Path) -> tuple[float, str]:
    write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    (output / "quantumatk-input.json").write_text(json.dumps({
        "symbols": atoms.get_chemical_symbols(),
        "positions_angstrom": atoms.positions.tolist(),
    }, indent=2, allow_nan=False) + "\n")
    worker = Path(__file__).resolve().with_name("_quantumatk_worker.py")
    log_path = output / "quantumatk-worker.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), str(worker), str(output)], cwd=output,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"QuantumATK worker failed; inspect {log_path}") from exc
    try:
        result = json.loads((output / "quantumatk-result.json").read_text())
        energy = result["energy_ev"]
        version = result["quantumatk_version"]
        if (isinstance(energy, bool) or not isinstance(energy, (int, float))
                or not math.isfinite(energy) or not isinstance(version, str) or not version.strip()):
            raise ValueError("Invalid QuantumATK result.")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"Invalid QuantumATK result; inspect {log_path}") from exc
    return float(energy), version.strip()
