import json
import hashlib
import importlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import types

import ase
from ase import Atoms
from ase.calculators.calculator import CalculationFailed
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.units import Hartree, Rydberg, kcal, mol
import pytest

from ase_calculator_workflows import SinglePointConfig, read_geometry, run_single_point
from ase_calculator_workflows.cli import main


GAUSSIAN_OUTPUT = """\
 Input orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          1           0        0.000000    0.000000    0.000000
      2          1           0        0.000000    0.000000    0.740000
 ---------------------------------------------------------------------
 SCF Done:  E(RHF) =  -1.100000     A.U. after 5 cycles
 Normal termination of Gaussian 16
"""

ORCA_OUTPUT = """\
 Number of atoms       ...                 2
 CARTESIAN COORDINATES (ANGSTROEM)
 ---------------------------------
 H      0.000000    0.000000    0.000000
 H      0.000000    0.000000    0.740000
 FINAL SINGLE POINT ENERGY       -1.100000
 ORCA TERMINATED NORMALLY
"""

NWCHEM_OUTPUT = """\

 Geometry "geometry" -> ""
 -------------------------

 Output coordinates in angstroms

 No. Tag Charge X Y Z
 ---------------------
 1 H 1.0 0.0 0.0 0.0
 2 H 1.0 0.0 0.0 0.74
 NWChem SCF Module
 Total SCF energy = -1.100000
 Total times  cpu: 1.0s
"""

FAKE_PSI4 = """\
import json
import os

__version__ = "test-version"
settings = {}

class core:
    @staticmethod
    def set_output_file(path, append):
        settings["output"] = path
        open(path, "w").close()

    @staticmethod
    def print_out(text):
        with open(settings["output"], "a") as out:
            out.write(text)

def set_num_threads(count):
    settings["threads"] = count

def set_options(options):
    settings.update(options)

def geometry(text):
    return text

def energy(method, molecule):
    if os.environ.get("FAKE_PSI4_FAIL"):
        raise RuntimeError("simulated Psi4 failure")
    with open(settings["output"], "a") as out:
        out.write(json.dumps({"method": method, "geometry": molecule,
                              "threads": settings["threads"],
                              "reference": settings["reference"]}) + "\\n")
    return float(os.environ.get("FAKE_PSI4_ENERGY", "-1.1"))
"""

FAKE_PYSCF = """\
import json
import os
from types import SimpleNamespace

__version__ = "test-pyscf"
settings = {}

def num_threads(count):
    settings["threads"] = count

class Molecule:
    def __init__(self, atom, basis, charge, spin, unit, output, verbose):
        self.atom = [(symbol, [float(x) for x in position]) for symbol, position in atom]
        self.basis = basis
        self.charge = charge
        self.spin = spin
        self.unit = unit
        self.stdout = open(output, "w")

class Solver:
    def __init__(self, molecule, reference):
        self.molecule = molecule
        self.reference = reference
        self.converged = not os.environ.get("FAKE_PYSCF_UNCONVERGED")
        self.xc = None

    def kernel(self):
        mol = self.molecule
        mol.stdout.write(json.dumps({"reference": self.reference, "xc": self.xc,
                                    "basis": mol.basis, "charge": mol.charge,
                                    "spin": mol.spin, "unit": mol.unit,
                                    "atom": mol.atom, "threads": settings["threads"]}))
        return float(os.environ.get("FAKE_PYSCF_ENERGY", "-1.1"))

gto = SimpleNamespace(M=Molecule)
lib = SimpleNamespace(num_threads=num_threads)
scf = SimpleNamespace(RHF=lambda mol: Solver(mol, "RHF"),
                      UHF=lambda mol: Solver(mol, "UHF"))
dft = SimpleNamespace(RKS=lambda mol: Solver(mol, "RKS"),
                      UKS=lambda mol: Solver(mol, "UKS"))
"""

FAKE_GPAW = """\
import json
import os
from ase.calculators.calculator import Calculator, all_changes

__version__ = "test-gpaw"

class GPAW(Calculator):
    implemented_properties = ["energy", "magmom"]

    def __init__(self, **kwargs):
        super().__init__()
        self.settings = kwargs

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_GPAW_FAIL"):
            raise RuntimeError("simulated GPAW SCF failure")
        with open(self.settings["txt"], "w") as out:
            json.dump({"settings": self.settings,
                       "positions": atoms.positions.tolist(),
                       "cell": atoms.cell.lengths().tolist(),
                       "pbc": atoms.pbc.tolist(),
                       "moments": atoms.get_initial_magnetic_moments().tolist(),
                       "threads": [os.environ.get(name) for name in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]}, out)
        self.results = {"energy": float(os.environ.get("FAKE_GPAW_ENERGY", "-5.25")),
                        "magmom": float(os.environ.get("FAKE_GPAW_MOMENT",
                                                       str(sum(atoms.get_initial_magnetic_moments()))))}
"""

FAKE_XTB = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_XTB_MODE", "")
if mode == "failure":
    print("simulated xTB failure")
    sys.exit(7)
args = sys.argv[1:]
Path("arguments.json").write_text(json.dumps({
    "args": args,
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
    "geometry": Path("geometry.xyz").read_text(),
}))
if "--gfnff" in args:
    charge = args[args.index("--chrg") + 1]
    if mode != "missing-version":
        print(" * xtb version 6.7.1 (test)")
    if mode != "wrong-method":
        print(" |                   G F N - F F                   |")
    if mode != "missing-summary":
        summary = "-2.0" if mode == "mismatch" else "nan" if mode == "summary-nan" else "-1.100000012300"
        print(f" :: total energy {summary} Eh ::")
    if mode != "missing-charge":
        charge = "nan" if mode == "charge-nan" else "5" if mode == "wrong-charge" else charge
        print(f" :: total charge {charge} e ::")
    energy = "nan" if mode == "nan" else "-1.100000012300"
    print(f" | TOTAL ENERGY {energy} Eh |")
    if mode == "duplicate-energy":
        print(f" | TOTAL ENERGY {energy} Eh |")
    if mode != "missing-termination":
        print("normal termination of xtb")
    sys.exit(0)
method = args[args.index("--gfn") + 1]
result = {"total energy": -2.0 if mode == "mismatch" else -1.10000001,
          "method": "GFN1-xTB" if mode == "wrong-method" else f"GFN{method}-xTB",
          "xtb version": "test-version"}
if mode == "json-nan":
    result["total energy"] = float("nan")
if mode == "json-huge":
    result["total energy"] = 10 ** 400
if mode == "missing-version":
    del result["xtb version"]
if mode == "bad-json":
    Path("xtbout.json").write_text("{")
elif mode != "missing-json":
    Path("xtbout.json").write_text(json.dumps(result))
energy = "nan" if mode == "nan" else "-1.100000012300"
print(f" | TOTAL ENERGY {energy} Eh |")
if mode == "duplicate-energy":
    print(f" | TOTAL ENERGY {energy} Eh |")
if mode != "missing-termination":
    print("normal termination of xtb")
"""

FAKE_CP2K = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_CP2K_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode != "missing-version":
    print(" CP2K| version string: CP2K version test")
if mode == "unconverged":
    print(" SCF run NOT converged")
elif mode != "missing-convergence":
    print(" SCF run converged in 7 steps")
energy = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-1.100000012300"
unit = "[a.u.]:" if mode == "legacy-energy" else "[hartree]"
if mode != "missing-energy":
    print(f" ENERGY| Total FORCE_EVAL ( QS ) energy {unit} {energy}")
if mode == "duplicate-energy":
    print(f" ENERGY| Total FORCE_EVAL ( QS ) energy {unit} {energy}")
if mode != "missing-termination":
    print(" PROGRAM ENDED AT 2026-01-01")
"""

FAKE_ESPRESSO = """\
import json
import os
from pathlib import Path
import re
import sys

mode = os.environ.get("FAKE_ESPRESSO_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode != "missing-version":
    print("     Program PWSCF v.7.6 starts")
if mode == "unconverged":
    print("     convergence NOT achieved after 100 iterations")
elif mode != "missing-convergence":
    print("     convergence has been achieved in 10 iterations")
input_text = Path("espresso.pwi").read_text()
if re.search(r"nspin\\s*=\\s*2", input_text):
    moment = "0.00" if mode == "wrong-spin" else "1.00"
    print(f"     total magnetization       = {moment} Bohr mag/cell")
energy = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-2.200000000"
if mode != "missing-energy":
    print(f"!    total energy              = {energy} Ry")
if mode == "duplicate-energy":
    print(f"!    total energy              = {energy} Ry")
if mode != "missing-termination":
    print("   JOB DONE.")
"""

FAKE_DFTB = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_DFTB_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode != "missing-version":
    print("|  DFTB+ release 26.1")
if mode != "missing-detail":
    detail = "SCC is NOT converged" if mode == "unconverged" else (
        "" if mode == "missing-convergence" else "SCC converged")
    Path("detailed.out").write_text(detail + "\\n")
energy = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-1.1000000123"
if mode != "missing-energy":
    print(f"Total Energy: {energy} H -29.93 eV")
if mode == "duplicate-energy":
    print(f"Total Energy: {energy} H -29.93 eV")
if mode != "missing-completion":
    print("DFTB+ running times")
"""

FAKE_QCHEM = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_QCHEM_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    print("simulated failure", file=sys.stderr)
    sys.exit(7)
if mode == "missing-output":
    sys.exit(0)
lines = []
if mode != "missing-version":
    lines.append(" Q-Chem 6.2, Q-Chem, Inc.")
if mode != "missing-convergence":
    lines.append("Convergence criterion met")
if mode == "unconverged":
    lines.append("SCF failed to converge")
if mode == "alpha-error":
    lines.append("ERROR: alpha_min")
energy = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-1.1000000123D+00"
if mode != "missing-energy":
    lines.append(f" Total energy in the final basis set = {energy}")
if mode == "duplicate-energy":
    lines.append(f" Total energy in the final basis set = {energy}")
if mode != "missing-termination":
    lines.append("Thank you very much for using Q-Chem")
Path(sys.argv[-1]).write_text("\\n".join(lines) + "\\n")
"""

FAKE_LAMMPS = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_LAMMPS_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    print("simulated failure", file=sys.stderr)
    sys.exit(7)
if mode != "missing-version":
    print("LAMMPS (22 Jul 2025 - Update 6)")
energy = "nan" if mode == "nan" else "invalid" if mode == "invalid" else "-0.012345"
if mode != "missing-energy":
    print(f"ASE_WORKFLOWS_ENERGY {energy}")
if mode == "duplicate-energy":
    print(f"ASE_WORKFLOWS_ENERGY {energy}")
if mode != "missing-completion":
    print("Total wall time: 0:00:00")
"""

FAKE_VASP = """\
import json
import os
from pathlib import Path
import re
import sys

from ase.io import read

mode = os.environ.get("FAKE_VASP_MODE", "")
if mode == "failure":
    print("simulated VASP failure", file=sys.stderr)
    sys.exit(7)
atoms = read("POSCAR")
incar = Path("INCAR").read_text()
ispin = int(re.search(r"ISPIN\\s*=\\s*(\\d+)", incar, re.I).group(1))
Path("arguments.json").write_text(json.dumps({
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
basis = "".join("<v>" + " ".join(str(x) for x in row) + "</v>" for row in atoms.cell)
positions = "".join("<v>" + " ".join(str(x) for x in row) + "</v>"
                    for row in atoms.get_scaled_positions())
species = "".join(f"<rc><c>{symbol}</c><c>1</c></rc>" for symbol in atoms.symbols)
forces = "<v>0 0 0</v>" * len(atoms)
structure = ("<crystal><varray name='basis'>" + basis + "</varray></crystal>"
             "<varray name='positions'>" + positions + "</varray>")
energy = "nan" if mode == "nan" else "-5.125"
scf = "<energy><i name='e_fr_energy'>-5.2</i><i name='e_0_energy'>-5.125</i></energy>"
if mode == "nan":
    scf = "<energy><i name='e_fr_energy'>nan</i><i name='e_0_energy'>nan</i></energy>"
spin_kpoints = "".join(
    f"<set comment='spin {i}'><set comment='kpoint 1'><r>0 1</r></set></set>"
    for i in range(1, ispin + 1)
)
xml = ("<modeling><kpoints><varray name='kpointlist'><v>0 0 0</v></varray>"
       "<varray name='weights'><v>1</v></varray></kpoints>"
       f"<parameters><i name='ISPIN' type='int'>{ispin}</i></parameters>"
       "<atominfo><array name='atoms'><set>" + species + "</set></array></atominfo>"
       "<structure name='initialpos'>" + structure + "</structure>"
       "<calculation><scstep>" + scf + "</scstep>"
       f"<energy><i name='e_fr_energy'>{energy}</i></energy>"
       "<structure>" + structure + "</structure>"
       "<varray name='forces'>" + forces + "</varray>"
       "<eigenvalues><array><set>" + spin_kpoints + "</set></array></eigenvalues>"
       "</calculation></modeling>")
if mode != "missing-xml":
    Path("vasprun.xml").write_text(xml)
version = "5.4.4" if mode == "old-version" else "6.4.3"
out = f" vasp.{version} synthetic test\\n"
if ispin == 2:
    out += " number of electron       1.0 magnetization       1.0\\n"
if mode == "unconverged":
    out += " aborting loop EDIFF was not reached (unconverged)\\n"
elif mode != "missing-convergence":
    out += " aborting loop because EDIFF is reached\\n"
if mode != "missing-termination":
    out += " General timing and accounting informations for this job:\\n"
Path("OUTCAR").write_text(out)
print("synthetic VASP output")
"""


@pytest.fixture
def molecule():
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])


@pytest.fixture
def water():
    return Atoms("OH2", positions=[[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]])


def executable(tmp_path, text, name="fake engine"):
    path = tmp_path / name
    path.write_text(f"#!{sys.executable}\nprint({text!r})\n")
    path.chmod(0o755)
    return str(path)


def config(engine_name, program, **overrides):
    values = dict(engine=engine_name, executable=program, method="HF", basis="STO-3G",
                  charge=0, multiplicity=1, nprocs=2)
    values.update(overrides)
    return SinglePointConfig(**values)


@pytest.fixture
def fake_xtb(tmp_path):
    path = tmp_path / "fake xtb"
    path.write_text(f"#!{sys.executable}\n" + FAKE_XTB)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_cp2k(tmp_path):
    path = tmp_path / "fake cp2k"
    path.write_text(f"#!{sys.executable}\n" + FAKE_CP2K)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_qchem(tmp_path):
    path = tmp_path / "fake qchem"
    path.write_text(f"#!{sys.executable}\n" + FAKE_QCHEM)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_gamess_us(tmp_path):
    path = tmp_path / "fake rungms"
    script = """\
import json
import os
from pathlib import Path
import re
import sys

mode = os.environ.get("FAKE_GAMESS_MODE", "")
input_file = Path(sys.argv[1])
text = input_file.read_text()
reference = re.search(r"SCFTYP=(\\w+)", text).group(1)
method = re.search(r"DFTTYP=(\\w+)", text)
label = reference if method is None else reference[0] + "-" + method.group(1)
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode != "missing-version":
    print("          *         GAMESS VERSION = 02 AUG 2018 (R2)         *")
if mode == "unconverged":
    print(" SCF IS UNCONVERGED, TOO MANY ITERATIONS")
if mode != "missing-convergence":
    print("          DENSITY CONVERGED")
energy = "nan" if mode == "nan" else "invalid" if mode == "invalid" else "-1.1000000123D+00"
if mode == "wrong-reference":
    label = "ROHF"
if mode != "missing-energy":
    print(f" FINAL {label} ENERGY IS {energy} AFTER 10 ITERATIONS")
if mode == "duplicate-energy":
    print(f" FINAL {label} ENERGY IS {energy} AFTER 10 ITERATIONS")
if mode != "missing-termination":
    print(" EXECUTION OF GAMESS TERMINATED NORMALLY")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


@pytest.mark.parametrize("method,basis,charge,multiplicity,gbasis,ngauss", [
    ("HF", "STO-3G", 0, 1, "STO", 3),
    ("PBE", "3-21G", 1, 2, "N21", 3),
    ("B3LYP", "6-31G", 0, 1, "N31", 6),
    ("B3LYP", "6-31G", 1, 2, "N31", 6),
])
def test_gamess_us_single_point(tmp_path, molecule, fake_gamess_us, method, basis,
                                charge, multiplicity, gbasis, ngauss):
    result = run_single_point(
        molecule, tmp_path / "run with spaces",
        config("gamess_us", fake_gamess_us, method=method, basis=basis,
               charge=charge, multiplicity=multiplicity, nprocs=1),
    )
    args = json.loads((result.output_dir / "arguments.json").read_text())
    assert args["threads"] == ["1"] * 3
    assert len(args["args"]) == 1
    assert re.fullmatch(r"gamess_[a-f0-9]{16}\.inp", args["args"][0])
    content = (result.output_dir / args["args"][0]).read_text()
    assert f"SCFTYP={'RHF' if multiplicity == 1 else 'UHF'}" in content
    assert f"ICHARG={charge}" in content and f"MULT={multiplicity}" in content
    assert "RUNTYP=ENERGY" in content and "UNITS=ANGS" in content
    assert f"GBASIS={gbasis}" in content and f"NGAUSS={ngauss}" in content
    assert ("DFTTYP=" in content) == (method != "HF")
    if method != "HF":
        assert f"DFTTYP={method}" in content
    assert result.energy_ev == pytest.approx(-1.1000000123 * Hartree)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["gamess_us_version"] == "02 AUG 2018 (R2)"
    assert metadata["settings"]["engine"] == "gamess_us"
    assert molecule.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "launcher failed"), ("missing-termination", "normal termination"),
    ("unconverged", "converged"), ("missing-convergence", "converged"),
    ("missing-energy", "converged"), ("duplicate-energy", "converged"),
    ("wrong-reference", "converged"), ("invalid", "invalid energy"),
    ("nan", "finite energy"), ("missing-version", "version"),
])
def test_gamess_us_failure(tmp_path, molecule, fake_gamess_us, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_GAMESS_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, config("gamess_us", fake_gamess_us, nprocs=1))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"nprocs": 2}, {"nprocs": 1, "method": "MP2"},
    {"nprocs": 1, "basis": "def2-SVP"},
])
def test_gamess_us_invalid_settings(tmp_path, molecule, fake_gamess_us, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", config("gamess_us", fake_gamess_us, **overrides))
    assert not (tmp_path / "run").exists()


def test_gamess_us_cli(tmp_path, molecule, fake_gamess_us, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "gamess_us", "--executable", fake_gamess_us,
                 "--method", "HF", "--basis", "STO-3G",
                 "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.fixture
def fake_lammps(tmp_path):
    path = tmp_path / "fake lammps"
    path.write_text(f"#!{sys.executable}\n" + FAKE_LAMMPS)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_turbomole(tmp_path):
    directory = tmp_path / "turbomole bin"
    directory.mkdir()
    script = """\
import json
import os
from pathlib import Path
import sys

program = Path(sys.argv[0]).name
mode = os.environ.get("FAKE_TURBOMOLE_MODE", "")
if program == "define":
    Path("received.in").write_text(sys.stdin.read())
    Path("environment.json").write_text(json.dumps({
        key: os.environ.get(key) for key in ("PARA_ARCH", "PARNODES", "OMP_NUM_THREADS")
    }))
else:
    if mode == "unconverged":
        Path("dscf_problem").touch()
    if mode != "missing-energy":
        value = "nan" if mode == "nan" else "-1.100000000D+00"
        end = "" if mode == "malformed-energy" else "$end\\n"
        Path("energy").write_text("$energy\\n 1 -1.0 0 0\\n 2 " + value + " 0 0\\n" + end)
if mode != "missing-termination" and not (program == "dscf" and mode == "dscf-termination"):
    print(program + " ended normally", file=sys.stderr)
if mode == "failure" or (program == "dscf" and mode == "dscf-failure"):
    sys.exit(2)
"""
    for name in ("define", "dscf"):
        path = directory / name
        path.write_text(f"#!{sys.executable}\n" + script)
        path.chmod(0o755)
    return str(directory / "define")


@pytest.mark.parametrize("method,charge,multiplicity", [
    ("HF", 0, 1), ("PBE", 1, 2), ("B3LYP", 0, 1),
])
def test_turbomole_single_point(tmp_path, molecule, fake_turbomole, monkeypatch,
                                method, charge, multiplicity):
    monkeypatch.setenv("PARA_ARCH", "MPI")
    monkeypatch.setenv("PARNODES", "8")
    result = run_single_point(
        molecule, tmp_path / "run with spaces",
        config("turbomole", fake_turbomole, method=method, basis="def2-SVP",
               charge=charge, multiplicity=multiplicity, nprocs=1),
    )
    define_input = (result.output_dir / "received.in").read_text()
    assert define_input == (result.output_dir / "define.in").read_text()
    assert "bb all def2-SVP\n" in define_input
    assert f"\n{charge}\n" in define_input
    assert ("dft\non\n" in define_input) == (method != "HF")
    if method != "HF":
        assert f"func {'pbe' if method == 'PBE' else 'b3-lyp'}\n" in define_input
    assert json.loads((result.output_dir / "environment.json").read_text()) == {
        "PARA_ARCH": None, "PARNODES": None, "OMP_NUM_THREADS": "1",
    }
    assert result.energy_ev == pytest.approx(-1.1 * Hartree)
    assert json.loads(result.metadata.read_text())["settings"]["engine"] == "turbomole"
    assert molecule.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "define failed"), ("missing-termination", "define failed"),
    ("dscf-failure", "dscf failed"), ("dscf-termination", "dscf failed"),
    ("unconverged", "SCF failed"), ("missing-energy", "Cannot read"),
    ("malformed-energy", "Cannot read"), ("nan", "finite energy"),
])
def test_turbomole_failures(tmp_path, molecule, fake_turbomole, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_TURBOMOLE_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, config("turbomole", fake_turbomole, nprocs=1))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"nprocs": 2}, {"nprocs": 1, "method": "MP2"},
    {"nprocs": 1, "multiplicity": 3},
])
def test_turbomole_invalid_settings(tmp_path, molecule, fake_turbomole, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", config("turbomole", fake_turbomole, **overrides))
    assert not (tmp_path / "run").exists()


def test_turbomole_cli(tmp_path, molecule, fake_turbomole, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "turbomole", "--executable", fake_turbomole,
                 "--method", "HF", "--basis", "STO-3G",
                 "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


def test_turbomole_missing_dscf(tmp_path, molecule, fake_turbomole):
    Path(fake_turbomole).with_name("dscf").unlink()
    with pytest.raises(FileNotFoundError, match="dscf executable"):
        run_single_point(molecule, tmp_path / "run", config("turbomole", fake_turbomole, nprocs=1))
    assert not (tmp_path / "run").exists()


@pytest.fixture
def fake_espresso(tmp_path):
    path = tmp_path / "fake pw.x"
    path.write_text(f"#!{sys.executable}\n" + FAKE_ESPRESSO)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_abinit(tmp_path):
    path = tmp_path / "fake abinit"
    script = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_ABINIT_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode == "missing-output":
    sys.exit(0)
lines = []
if mode != "missing-version":
    lines.append(".Version 10.0.3 of ABINIT, released 2024.")
if mode != "unconverged":
    lines.append(" At SCF step 6, etot is converged :")
energy = "nan" if mode == "nan" else "invalid" if mode == "invalid" else "-1.2345678901D+00"
if mode != "missing-energy":
    lines.append(f"           etotal     {energy}")
if mode == "duplicate-energy":
    lines.append(f"           etotal     {energy}")
if mode != "missing-completion":
    lines.append(" Calculation completed.")
Path("abinit.abo").write_text("\\n".join(lines) + "\\n")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_cfour(tmp_path):
    path = tmp_path / "fake xcfour"
    script = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_CFOUR_MODE", "")
zmat = Path("ZMAT").read_text()
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
    "basis": Path("GENBAS").read_text(),
}))
if mode == "failure":
    sys.exit(7)
if mode != "missing-version":
    print("                      Version 2.1")
if mode != "unconverged":
    print("  SCF has converged.")
print("     E(SCF)=        -1.116759309043    0.0000000000D+00")
print("--executable xvscf finished with status 0 in 0.01 seconds (walltime).")
energy = "-1.116759309043"
if "CALC_LEVEL=MP2" in zmat:
    energy = "-1.129"
    if mode != "missing-method":
        print(f" Total MP2 energy = {energy} a.u.")
    print("--executable xintprc finished with status 0 in 0.01 seconds (walltime).")
elif "CALC_LEVEL=CCSD" in zmat:
    energy = "-1.137"
    if mode != "missing-cc-convergence":
        print("   The CC iterations have converged.")
    if mode != "missing-method":
        if "CALC_LEVEL=CCSD[T]" in zmat:
            print(f" E(CCSD(T)) = {energy}")
        else:
            print(f" The total energy is {energy} a.u.")
    print("--executable xvcc finished with status 0 in 0.01 seconds (walltime).")
if mode == "bad-status":
    print("--executable xjoda finished with status 1 in 0.01 seconds (walltime).")
final = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-2.0" if mode == "mismatch" else energy
if mode != "missing-energy":
    print(f"  The final electronic energy is {final} a.u.")
if mode == "duplicate-energy":
    print(f"  The final electronic energy is {final} a.u.")
if mode != "missing-termination":
    print("  This computation required 0.02 seconds (walltime).")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_molpro(tmp_path):
    path = tmp_path / "fake molpro"
    script = """\
import json
import os
from pathlib import Path
import re
import sys
from ase.io import read

mode = os.environ.get("FAKE_MOLPRO_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
    "options": os.environ.get("MOLPRO_OPTIONS"),
}))
if mode == "failure":
    sys.exit(7)
if mode == "missing-output":
    sys.exit(0)
text = Path("calculation.inp").read_text()
charge = int(re.search(r"charge=(-?\\d+)", text).group(1))
electrons = (int(read("geometry.xyz").numbers.sum()) - charge) // 2
if mode == "wrong-electrons":
    electrons += 1
lines = [
    " Version 2012.1 linked May 6 2015",
    "1PROGRAM * RHF-SCF (CLOSED SHELL)",
    f" NUMBER OF ELECTRONS: {electrons}+ {electrons}- SPACE SYMMETRY=1",
    " CONVERGENCE THRESHOLDS: 1.00E-05 (Density) 1.00E-07 (Energy)",
    " ITERATION DDIFF GRAD ENERGY",
    " 1 0.000D+00 0.000D+00 -1.10000000",
    " 2 0.300D-02 0.200D-03 -1.11675930",
]
density = "0.200D-04" if mode == "unconverged" else "0.200D-06"
last = "-1.0" if mode == "wrong-energy" else "-1.11675930"
lines.append(f" 3 {density} 0.100D-06 {last}")
lines.extend(["", " Final occupancy: 1", "", " !RHF STATE 1.1 Energy -1.11675930000"])
if mode == "nan":
    lines[-1] = " !RHF STATE 1.1 Energy nan"
if mode == "duplicate":
    lines.append(" !RHF STATE 1.1 Energy -1.11675930000")
if mode != "missing-termination":
    lines.append(" Variable memory released")
if mode == "missing-version":
    lines.pop(0)
Path("calculation.out").write_text("\\n".join(lines) + "\\n")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


def molpro_config(program, **overrides):
    values = dict(method="HF", basis="STO-3G", nprocs=1)
    values.update(overrides)
    return config("molpro", program, **values)


def test_molpro_single_point(tmp_path, water, fake_molpro, monkeypatch):
    water.positions += [1.5, -2, 3]
    original = water.copy()
    monkeypatch.setenv("MOLPRO_OPTIONS", "--geometry")
    result = run_single_point(water, tmp_path / "run with spaces",
                              molpro_config(fake_molpro, charge=2))
    inp = (result.output_dir / "calculation.inp").read_text()
    assert "symmetry,nosym" in inp and "orient,noorient" in inp
    assert "geometry=geometry.xyz" in inp and "basis=STO-3G" in inp
    assert "{rhf;wf,charge=2,spin=0,sym=1}" in inp
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(original.positions)
    args = json.loads((result.output_dir / "arguments.json").read_text())
    assert args["args"] == ["-n", "1", "-d", ".", "-W", ".", "-I", ".",
                            "--nouse-logfile", "--no-xml-output", "calculation.inp"]
    assert args["threads"] == ["1"] * 3 and args["options"] is None
    assert result.energy_ev == pytest.approx(-1.1167593 * Hartree)
    assert json.loads(result.metadata.read_text())["molpro_version"] == "2012.1"
    assert water.positions == pytest.approx(original.positions) and water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-output", "did not produce output"),
    ("unconverged", "converged"), ("wrong-energy", "converged"),
    ("wrong-electrons", "electron count"), ("nan", "invalid SCF data"),
    ("duplicate", "completed RHF"), ("missing-termination", "completed RHF"),
    ("missing-version", "version"),
])
def test_molpro_failures(tmp_path, molecule, fake_molpro, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_MOLPRO_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, molpro_config(fake_molpro))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"basis": "unknown"}, {"nprocs": 2},
    {"multiplicity": 3}, {"charge": 2},
])
def test_molpro_invalid_settings(tmp_path, molecule, fake_molpro, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", molpro_config(fake_molpro, **overrides))
    assert not (tmp_path / "run").exists()


def test_molpro_cli(tmp_path, molecule, fake_molpro, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "molpro", "--executable", fake_molpro, "--method", "HF",
                 "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions,charge,expected", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, -1.1167593),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 0, -74.9636308),
])
def test_installed_molpro(tmp_path, symbols, positions, charge, expected):
    program = os.environ.get("ASE_WORKFLOWS_MOLPRO_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_MOLPRO_EXECUTABLE to a licensed Molpro executable")
    result = run_single_point(Atoms(symbols, positions=positions), tmp_path / "run",
                              molpro_config(program, charge=charge))
    assert result.energy_ev / Hartree == pytest.approx(expected, abs=1e-4)
    assert json.loads(result.metadata.read_text())["molpro_version"]


@pytest.fixture
def fake_genbas(tmp_path):
    path = tmp_path / "GENBAS source"
    path.write_text("test basis library\n")
    return str(path)


def cfour_config(program, genbas, **overrides):
    values = dict(method="HF", basis="STO-3G", nprocs=1, cfour_genbas=genbas)
    values.update(overrides)
    return config("cfour", program, **values)


@pytest.mark.parametrize("method,level,energy", [
    ("HF", "SCF", -1.116759309043), ("MP2", "MP2", -1.129),
    ("CCSD", "CCSD", -1.137), ("CCSD(T)", "CCSD[T]", -1.137),
])
def test_cfour_single_point(tmp_path, water, fake_cfour, fake_genbas, method, level, energy):
    water.positions += [2.0, -3.0, 4.0]
    water.set_initial_charges([0.3, -0.1, -0.2])
    water.set_initial_magnetic_moments([2, 1, 1])
    original = water.copy()
    result = run_single_point(
        water, tmp_path / "run with spaces", cfour_config(fake_cfour, fake_genbas, method=method, charge=2),
    )
    zmat = (result.output_dir / "ZMAT").read_text()
    assert f"CALC_LEVEL={level},CHARGE=2,MULTIPLICITY=1,REFERENCE=RHF" in zmat
    assert "COORD=CARTESIAN,UNITS=ANGSTROM,BASIS=STO-3G" in zmat
    assert "SYMMETRY=OFF,DERIV_LEVEL=ZERO,FROZEN_CORE=OFF,CC_PROGRAM=VCC" in zmat
    coords = [line.split() for line in zmat.splitlines()[1:4]]
    assert [row[0] for row in coords] == water.get_chemical_symbols()
    assert [[float(value) for value in row[1:]] for row in coords] == pytest.approx(original.positions)
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(original.positions)
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": [], "threads": ["1"] * 3, "basis": "test basis library\n",
    }
    assert result.energy_ev == pytest.approx(energy * Hartree)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["cfour_version"] == "2.1"
    assert metadata["settings"]["cfour_genbas"] == fake_genbas
    assert water.positions == pytest.approx(original.positions)
    assert water.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert water.get_initial_magnetic_moments() == pytest.approx(original.get_initial_magnetic_moments())
    assert water.calc is None


@pytest.mark.parametrize("mode,method,message", [
    ("failure", "HF", "failed"), ("unconverged", "HF", "SCF convergence"),
    ("missing-energy", "HF", "normal termination"), ("duplicate-energy", "HF", "normal termination"),
    ("missing-termination", "HF", "normal termination"), ("bad-status", "HF", "normal termination"),
    ("invalid", "HF", "invalid energy"), ("nan", "HF", "finite energy"),
    ("mismatch", "HF", "energies differ"), ("missing-version", "HF", "version"),
    ("missing-method", "MP2", "MP2 energy"),
    ("missing-cc-convergence", "CCSD", "coupled-cluster convergence"),
    ("missing-method", "CCSD(T)", "CCSD.T. energy"),
])
def test_cfour_failures(tmp_path, molecule, fake_cfour, fake_genbas, monkeypatch, mode, method, message):
    monkeypatch.setenv("FAKE_CFOUR_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, cfour_config(fake_cfour, fake_genbas, method=method))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"basis": "def2-SVP"}, {"nprocs": 2},
    {"multiplicity": 2}, {"charge": 2}, {"cfour_genbas": None},
])
def test_cfour_invalid_settings(tmp_path, molecule, fake_cfour, fake_genbas, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", cfour_config(fake_cfour, fake_genbas, **overrides))
    assert not (tmp_path / "run").exists()


def test_cfour_genbas_validation(tmp_path, molecule, fake_cfour, fake_genbas):
    empty = tmp_path / "empty"
    empty.touch()
    with pytest.raises(ValueError, match="nonempty GENBAS"):
        run_single_point(molecule, tmp_path / "run", cfour_config(fake_cfour, str(empty)))
    with pytest.raises(ValueError, match="CFOUR-specific"):
        run_single_point(molecule, tmp_path / "run", config("openmolcas", fake_cfour, nprocs=1, cfour_genbas=fake_genbas))
    assert not (tmp_path / "run").exists()


def test_cfour_cli(tmp_path, molecule, fake_cfour, fake_genbas, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "cfour", "--executable", fake_cfour,
                 "--method", "MP2", "--basis", "STO-3G", "--cfour-genbas", fake_genbas,
                 "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("method,expected", [
    ("HF", -74.964328738906), ("MP2", -75.002378696372),
    ("CCSD", -75.017758174296), ("CCSD(T)", -75.017834877377),
])
def test_installed_cfour(tmp_path, method, expected):
    program = os.environ.get("ASE_WORKFLOWS_CFOUR_EXECUTABLE")
    genbas = os.environ.get("ASE_WORKFLOWS_CFOUR_GENBAS")
    if not program or not genbas:
        pytest.skip("Set ASE_WORKFLOWS_CFOUR_EXECUTABLE and ASE_WORKFLOWS_CFOUR_GENBAS")
    x = 0.99 * math.sin(math.radians(53))
    z = 0.99 * math.cos(math.radians(53))
    atoms = Atoms("OH2", positions=[[0, 0, 0], [x, 0, z], [-x, 0, z]])
    result = run_single_point(atoms, tmp_path / "run", cfour_config(program, genbas, method=method))
    assert result.energy_ev / Hartree == pytest.approx(expected, abs=1e-5)
    assert json.loads(result.metadata.read_text())["cfour_version"]


@pytest.fixture
def siesta_pseudos(tmp_path):
    paths = {}
    for symbol, number, valence in (("H", 1, 1), ("O", 8, 6)):
        path = tmp_path / f"source {symbol}.psml"
        path.write_text(
            '<psml xmlns="http://esl.cecam.org/PSML/ns/1.1">'
            f'<pseudo-atom-spec atomic-label="{symbol}" atomic-number="{number}" z-pseudo="{valence}"/>'
            '</psml>'
        )
        paths[symbol] = str(path)
    return paths


@pytest.fixture
def fake_siesta(tmp_path):
    path = tmp_path / "fake siesta"
    script = """\
import json
import os
from pathlib import Path
import re
import sys

mode = os.environ.get("FAKE_SIESTA_MODE", "")
fdf = Path("siesta.fdf").read_text()
species = re.search(r"%block ChemicalSpeciesLabel\\n(.*?)\\n%endblock", fdf, re.S).group(1).splitlines()
coordinates = re.search(r"%block AtomicCoordinatesAndAtomicSpecies\\n(.*?)\\n%endblock", fdf, re.S).group(1).splitlines()
valences = {line.split()[0]: {"H": 1, "O": 6}[line.split()[2]] for line in species}
count = sum(valences[line.split()[-1]] for line in coordinates)
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
    "pseudos": [Path(line.split()[2] + ".psml").exists() for line in species],
}))
if mode == "failure":
    sys.exit(7)
if mode != "missing-version":
    print("Version         : 5.4.2")
print("redata: Spin configuration = " + ("polarized" if mode == "spin" else "none"))
print("Total number of electrons: " + ("NaN" if mode == "bad-count" else str(count + (mode == "count"))))
if mode != "unconverged":
    print("SCF cycle converged after 6 iterations")
if mode != "missing-energy":
    print("siesta: Final energy (eV):")
    energy = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-31.424448"
    print("siesta:         Total = " + energy)
    if mode == "duplicate-energy":
        print("siesta:         Total = " + energy)
if mode != "missing-termination":
    print(">> End of run: today")
    print("Job completed")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


def siesta_config(program, pseudos, **overrides):
    values = dict(method="PBE", basis="DZP", nprocs=1, siesta_vacuum=6.0,
                  siesta_mesh_cutoff=100.0, siesta_pseudopotentials=pseudos)
    values.update(overrides)
    return config("siesta", program, **values)


@pytest.mark.parametrize("basis", ["SZ", "DZ", "DZP"])
def test_siesta_single_point(tmp_path, water, fake_siesta, siesta_pseudos, basis):
    water.positions += [2.0, -3.0, 4.0]
    water.set_initial_charges([0.3, -0.1, -0.2])
    water.set_initial_magnetic_moments([2, 1, 1])
    original = water.copy()
    result = run_single_point(water, tmp_path / "run with spaces", siesta_config(fake_siesta, siesta_pseudos, basis=basis))
    fdf = (result.output_dir / "siesta.fdf").read_text()
    assert f"PAO.BasisSize {basis}" in fdf
    assert "XC.authors PBE" in fdf and "MeshCutoff 100 Ry" in fdf
    lines = fdf.split("%block AtomicCoordinatesAndAtomicSpecies\n")[1].split("%endblock")[0].splitlines()
    assert all("." in token for line in lines for token in line.split()[:3])
    assert [line.split()[-1] for line in lines] == ["1", "2", "2"]
    positions = [[float(token) for token in line.split()[:3]] for line in lines]
    assert positions == pytest.approx(original.positions - original.positions.min(axis=0) + 6.0)
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["siesta.fdf"], "threads": ["1"] * 3, "pseudos": [True, True],
    }
    assert result.energy_ev == pytest.approx(-31.424448)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["siesta_version"] == "5.4.2"
    assert metadata["settings"]["siesta_pseudopotentials"] == siesta_pseudos
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(original.positions)
    assert water.positions == pytest.approx(original.positions)
    assert water.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert water.get_initial_magnetic_moments() == pytest.approx(original.get_initial_magnetic_moments())
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("unconverged", "SCF convergence"),
    ("missing-energy", "normal termination"), ("duplicate-energy", "normal termination"),
    ("missing-termination", "normal termination"), ("invalid", "invalid energy"),
    ("nan", "finite energy"), ("count", "electron count"), ("bad-count", "electron count"),
    ("spin", "electron count or spin"), ("missing-version", "version"),
])
def test_siesta_failures(tmp_path, molecule, fake_siesta, siesta_pseudos, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_SIESTA_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, siesta_config(fake_siesta, {"H": siesta_pseudos["H"]}))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "plane-wave"}, {"nprocs": 2}, {"charge": 2},
    {"multiplicity": 2}, {"siesta_vacuum": None}, {"siesta_vacuum": 0},
    {"siesta_vacuum": float("inf")}, {"siesta_mesh_cutoff": -1},
    {"siesta_pseudopotentials": None}, {"siesta_pseudopotentials": {}},
])
def test_siesta_invalid_settings(tmp_path, molecule, fake_siesta, siesta_pseudos, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run",
                         siesta_config(fake_siesta, {"H": siesta_pseudos["H"]}, **overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("content", [
    "not xml", '<bad><pseudo-atom-spec atomic-label="H" atomic-number="1" z-pseudo="1"/></bad>',
    '<psml><pseudo-atom-spec atomic-label="O" atomic-number="8" z-pseudo="1"/></psml>',
    '<psml><pseudo-atom-spec atomic-label="H" atomic-number="1" z-pseudo="0.5"/></psml>',
    '<psml><pseudo-atom-spec atomic-label="H" atomic-number="1" z-pseudo="NaN"/></psml>',
])
def test_siesta_invalid_pseudopotential(tmp_path, molecule, fake_siesta, content):
    pseudo = tmp_path / "H.psml"
    pseudo.write_text(content)
    with pytest.raises(ValueError, match="PSML"):
        run_single_point(molecule, tmp_path / "run", siesta_config(fake_siesta, {"H": str(pseudo)}))
    assert not (tmp_path / "run").exists()


def test_siesta_invalid_geometry_and_other_engine_options(tmp_path, molecule, fake_siesta, siesta_pseudos):
    pseudos = {"H": siesta_pseudos["H"]}
    molecule.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(molecule, tmp_path / "run", siesta_config(fake_siesta, pseudos))
    molecule.pbc = False
    with pytest.raises(ValueError, match="precision"):
        run_single_point(molecule, tmp_path / "run", siesta_config(fake_siesta, pseudos, siesta_vacuum=1e30))
    with pytest.raises(ValueError, match="SIESTA-specific"):
        run_single_point(molecule, tmp_path / "run", config("openmolcas", fake_siesta, siesta_vacuum=6))
    assert not (tmp_path / "run").exists()


def test_siesta_odd_valence_count(tmp_path, fake_siesta):
    pseudo = tmp_path / "He.psml"
    pseudo.write_text('<psml><pseudo-atom-spec atomic-label="He" atomic-number="2" z-pseudo="1"/></psml>')
    with pytest.raises(ValueError, match="even valence"):
        run_single_point(Atoms("He"), tmp_path / "run", siesta_config(fake_siesta, {"He": str(pseudo)}))
    assert not (tmp_path / "run").exists()


def test_siesta_cli(tmp_path, molecule, fake_siesta, siesta_pseudos, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "siesta", "--executable", fake_siesta, "--method", "PBE",
            "--basis", "DZP", "--charge", "0", "--multiplicity", "1",
            "--siesta-vacuum", "6", "--siesta-mesh-cutoff", "100",
            "--siesta-pseudopotential", "H", siesta_pseudos["H"]]
    assert main(args + ["--siesta-pseudopotential", "H", siesta_pseudos["H"]]) == 1
    assert "only once" in capsys.readouterr().err
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("formula,basis", [("H2", "SZ"), ("H2", "DZ"), ("H2", "DZP"), ("OH2", "DZP")])
def test_installed_siesta(tmp_path, formula, basis):
    program = os.environ.get("ASE_WORKFLOWS_SIESTA_EXECUTABLE")
    directory = os.environ.get("ASE_WORKFLOWS_SIESTA_PSEUDOS")
    if not program or not directory:
        pytest.skip("Set ASE_WORKFLOWS_SIESTA_EXECUTABLE and ASE_WORKFLOWS_SIESTA_PSEUDOS")
    if formula == "H2":
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    else:
        atoms = Atoms("OH2", positions=[[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]])
    pseudos = {symbol: str(Path(directory) / f"{symbol}.psml") for symbol in set(atoms.get_chemical_symbols())}
    result = run_single_point(atoms, tmp_path / "run with spaces", siesta_config(program, pseudos, basis=basis))
    assert math.isfinite(result.energy_ev)
    assert json.loads(result.metadata.read_text())["siesta_version"]


@pytest.fixture
def fake_dalton(tmp_path):
    path = tmp_path / "dalton"
    script = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_DALTON_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "launcher": os.environ.get("DALTON_LAUNCHER"),
    "processes": os.environ.get("DALTON_NUM_MPI_PROCS"),
    "outfile": os.environ.get("OUTFIL"),
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode == "missing-output":
    sys.exit(0)
method = "DFT" if ".DFT" in Path("calculation.dal").read_text() else "HF"
energy = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-1.116759309043"
converged = "-1.0" if mode == "mismatch" else "-1.116759309043"
lines = []
if mode != "missing-version":
    lines.append("    This is output from DALTON release Dalton2018.2 (2019)")
if mode != "unconverged":
    lines.append(f"@     Converged SCF energy, gradient: {converged} 1.0D-08")
if mode != "missing-energy":
    lines.append(f"@    Final {method} energy:  {energy}")
if mode == "duplicate-energy":
    lines.append(f"@    Final {method} energy:  {energy}")
if mode != "missing-termination":
    lines.extend([" | End of Wave Function Section (SIRIUS) |",
                  " Total wall time used in DALTON: 0.00 seconds"])
Path("calculation.out").write_text("\\n".join(lines) + "\\n")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


def dalton_config(program, **overrides):
    values = dict(method="HF", basis="STO-3G", nprocs=1)
    values.update(overrides)
    return config("dalton", program, **values)


@pytest.mark.parametrize("method", ["HF", "PBE", "B3LYP"])
def test_dalton_single_point(tmp_path, water, fake_dalton, monkeypatch, method):
    monkeypatch.setenv("DALTON_LAUNCHER", "custom")
    monkeypatch.setenv("DALTON_NUM_MPI_PROCS", "8")
    monkeypatch.setenv("OUTFIL", "elsewhere")
    water = water[[1, 0, 2]]
    water.positions += [2.0, -3.0, 4.0]
    water.set_initial_charges([0.3, -0.1, -0.2])
    water.set_initial_magnetic_moments([2, 1, 1])
    original = water.copy()
    result = run_single_point(water, tmp_path / "run", dalton_config(fake_dalton, method=method, charge=2))
    mol = (result.output_dir / "calculation.mol").read_text()
    dal = (result.output_dir / "calculation.dal").read_text()
    assert "STO-3G" in mol
    assert "Atomtypes=2 Charge=2 Nosymmetry Angstrom" in mol
    assert "Charge=8.0 Atoms=1" in mol and "Charge=1.0 Atoms=2" in mol
    coordinate_lines = [line.split() for line in mol.splitlines() if line.startswith(("H ", "O "))]
    assert [line[0] for line in coordinate_lines] == ["H", "H", "O"]
    assert [[float(value) for value in line[1:]] for line in coordinate_lines] == pytest.approx(
        original.positions[[0, 2, 1]]
    )
    assert (".HF\n" in dal) == (method == "HF")
    assert (f".DFT\n{method}\n" in dal) == (method != "HF")
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(original.positions)
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["-D", "-noappend", "-noarch", "-t", str(result.output_dir / "scratch"),
                 "-N", "1", "-omp", "1", "calculation"],
        "launcher": None, "processes": None, "outfile": None, "threads": ["1"] * 3,
    }
    assert result.energy_ev == pytest.approx(-1.116759309043 * Hartree)
    assert json.loads(result.metadata.read_text())["dalton_version"] == "Dalton2018.2"
    assert water.positions == pytest.approx(original.positions)
    assert water.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert water.get_initial_magnetic_moments() == pytest.approx(original.get_initial_magnetic_moments())
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-output", "did not produce output"),
    ("unconverged", "SCF convergence"), ("missing-energy", "final energy"),
    ("duplicate-energy", "final energy"), ("missing-termination", "normal termination"),
    ("invalid", "invalid energy"), ("nan", "finite energy"),
    ("mismatch", "energies differ"), ("missing-version", "version"),
])
def test_dalton_failures(tmp_path, molecule, fake_dalton, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_DALTON_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, dalton_config(fake_dalton))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "CCSD"}, {"basis": "def2-SVP"}, {"nprocs": 2},
    {"multiplicity": 2}, {"charge": 2},
])
def test_dalton_invalid_settings(tmp_path, molecule, fake_dalton, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", dalton_config(fake_dalton, **overrides))
    assert not (tmp_path / "run").exists()


def test_dalton_rejects_paths_with_spaces(tmp_path, molecule, fake_dalton):
    with pytest.raises(ValueError, match="Dalton output paths"):
        run_single_point(molecule, tmp_path / "run with spaces", dalton_config(fake_dalton))
    unsafe_dir = tmp_path / "unsafe dir"
    unsafe_dir.mkdir()
    unsafe = unsafe_dir / "dalton"
    unsafe.write_text("#!/bin/sh\nexit 0\n")
    unsafe.chmod(0o755)
    with pytest.raises(ValueError, match="Dalton executable paths"):
        run_single_point(molecule, tmp_path / "run", dalton_config(str(unsafe)))
    assert not (tmp_path / "run").exists()
    assert not (tmp_path / "run with spaces").exists()


def test_dalton_cli(tmp_path, molecule, fake_dalton, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "dalton", "--executable", fake_dalton,
                 "--method", "HF", "--basis", "STO-3G",
                 "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("method,expected", [
    ("HF", -1.116759309043), ("PBE", -1.152072353773), ("B3LYP", -1.158617468086),
])
def test_installed_dalton(tmp_path, method, expected):
    program = os.environ.get("ASE_WORKFLOWS_DALTON_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_DALTON_EXECUTABLE to run Dalton integration tests")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    result = run_single_point(atoms, tmp_path / "run", dalton_config(program, method=method))
    assert result.energy_ev / Hartree == pytest.approx(expected, abs=1e-4)
    assert json.loads(result.metadata.read_text())["dalton_version"]


@pytest.mark.parametrize("basis,charge", [("3-21G", 0), ("6-31G", 2), ("6-31G", -2)])
def test_installed_dalton_water(tmp_path, water, basis, charge):
    program = os.environ.get("ASE_WORKFLOWS_DALTON_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_DALTON_EXECUTABLE to run Dalton integration tests")
    result = run_single_point(water, tmp_path / "run", dalton_config(program, basis=basis, charge=charge))
    assert result.energy_ev < 0
    text = (result.output_dir / "calculation.out").read_text()
    assert re.search(rf"Total charge of molecule:\s+{charge}\b", text)


@pytest.fixture
def fake_openmolcas(tmp_path):
    path = tmp_path / "fake pymolcas"
    script = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_OPENMOLCAS_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "workdir": os.environ.get("WorkDir"),
    "project": os.environ.get("Project"),
    "nprocs": os.environ.get("MOLCAS_NPROCS"),
    "threads": [os.environ.get(name) for name in
                ("MOLCAS_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode != "missing-version":
    print(" OPENMOLCASOPENMOLCA    version: v25.02 ?")
if mode != "unconverged":
    print(" Convergence after  4 Macro Iterations")
input_text = Path("calculation.input").read_text()
label = "KS-DFT" if "KSDFT" in input_text else "SCF"
energy = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-1.1167593075"
if mode != "missing-energy":
    print(f"::    Total {label} energy              {energy}")
if mode == "duplicate-energy":
    print(f"::    Total {label} energy              {energy}")
rc = "_RC_NOT_CONVERGED_" if mode == "bad-module" else "_RC_ALL_IS_WELL_"
print(f"--- Stop Module: scf at time /rc={rc} ---")
if mode != "missing-termination":
    print(".# Happy landing! #.")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


def openmolcas_config(program, **overrides):
    values = dict(method="HF", basis="STO-3G", nprocs=1)
    values.update(overrides)
    return config("openmolcas", program, **values)


@pytest.mark.parametrize("method", ["HF", "PBE", "B3LYP"])
def test_openmolcas_single_point(tmp_path, water, fake_openmolcas, method):
    water.positions += [2.0, -3.0, 4.0]
    water.set_initial_charges([0.3, -0.1, -0.2])
    water.set_initial_magnetic_moments([2, 1, 1])
    original = water.copy()
    result = run_single_point(
        water, tmp_path / "run with spaces", openmolcas_config(fake_openmolcas, method=method, charge=2),
    )
    text = (result.output_dir / "calculation.input").read_text()
    assert "&GATEWAY" in text and "&SEWARD" in text and "&SCF" in text
    assert "COORD = geometry.xyz" in text and "BASIS = STO-3G" in text
    assert "GROUP = NOSYM" in text and "CHARGE = 2" in text and "ITERATIONS = 100" in text
    assert (f"KSDFT = {method}" in text) == (method != "HF")
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(original.positions)
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["-ign", "calculation.input"], "workdir": str(result.output_dir / "scratch"),
        "project": "calculation", "nprocs": "1", "threads": ["1"] * 4,
    }
    assert result.energy_ev == pytest.approx(-1.1167593075 * Hartree)
    assert json.loads(result.metadata.read_text())["openmolcas_version"] == "v25.02"
    assert water.positions == pytest.approx(original.positions)
    assert water.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert water.get_initial_magnetic_moments() == pytest.approx(original.get_initial_magnetic_moments())
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-termination", "normal termination"),
    ("unconverged", "SCF convergence"), ("bad-module", "SCF convergence"),
    ("missing-energy", "final SCF energy"), ("duplicate-energy", "final SCF energy"),
    ("invalid", "invalid energy"), ("nan", "finite energy"), ("missing-version", "version"),
])
def test_openmolcas_failures(tmp_path, molecule, fake_openmolcas, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_OPENMOLCAS_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, openmolcas_config(fake_openmolcas))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "CASSCF"}, {"basis": "def2-SVP"}, {"nprocs": 2},
    {"multiplicity": 2}, {"charge": 2},
])
def test_openmolcas_invalid_settings(tmp_path, molecule, fake_openmolcas, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", openmolcas_config(fake_openmolcas, **overrides))
    assert not (tmp_path / "run").exists()


def test_openmolcas_cli(tmp_path, molecule, fake_openmolcas, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "openmolcas", "--executable", fake_openmolcas,
                 "--method", "HF", "--basis", "STO-3G",
                 "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("method,expected", [
    ("HF", -1.1167593075), ("PBE", -1.1520727937),
    ("B3LYP", -1.1654184103),
])
def test_installed_openmolcas(tmp_path, method, expected):
    program = os.environ.get("ASE_WORKFLOWS_OPENMOLCAS_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_OPENMOLCAS_EXECUTABLE to run OpenMolcas integration tests")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    result = run_single_point(atoms, tmp_path / "run with spaces", openmolcas_config(program, method=method))
    assert result.energy_ev / Hartree == pytest.approx(expected, abs=1e-5)
    assert json.loads(result.metadata.read_text())["openmolcas_version"]


@pytest.mark.parametrize("basis,charge", [("3-21G", 0), ("6-31G", 2)])
def test_installed_openmolcas_water(tmp_path, water, basis, charge):
    program = os.environ.get("ASE_WORKFLOWS_OPENMOLCAS_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_OPENMOLCAS_EXECUTABLE to run OpenMolcas integration tests")
    result = run_single_point(water, tmp_path / "run", openmolcas_config(program, basis=basis, charge=charge))
    assert result.energy_ev < 0
    text = (result.output_dir / "openmolcas.log").read_text()
    assert re.search(rf"Molecular charge\s+{charge}\.000\b", text)


@pytest.fixture
def fake_mopac(tmp_path):
    path = tmp_path / "fake mopac"
    script = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_MOPAC_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode == "missing-output":
    sys.exit(0)
keywords = Path("calculation.mop").read_text().splitlines()[0].split()
method = "PM3" if mode == "wrong-method" else keywords[0]
charge = "99" if mode == "wrong-charge" else next(k.split("=")[1] for k in keywords if k.startswith("CHARGE="))
version = "21.0" if mode == "old-version" else "23.2.6"
lines = [
    f" ** MOPAC v{version} **",
    f" {method} CALCULATION RESULTS",
    f" *                 CHARGE ON SYSTEM = {charge}",
]
if "DOUBLET" in keywords:
    beta = 1 if mode == "wrong-spin" else 0
    lines.extend([" UHF CALCULATION, NO. OF ALPHA ELECTRONS = 1",
                  f"                  NO. OF BETA  ELECTRONS = {beta}"])
else:
    lines.append(" RHF CALCULATION, NO. OF DOUBLY OCCUPIED LEVELS = 1")
if mode != "wrong-task":
    lines.append(" 1SCF WAS SPECIFIED, SO BFGS WAS NOT USED")
if mode != "unconverged":
    lines.append(" SCF FIELD WAS ACHIEVED")
value = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-31.74841"
if mode != "missing-energy":
    lines.append(f" FINAL HEAT OF FORMATION = {value} KCAL/MOL = -132.0 KJ/MOL")
if mode == "duplicate-energy":
    lines.append(f" FINAL HEAT OF FORMATION = {value} KCAL/MOL")
if mode != "missing-termination":
    lines.append(" * JOB ENDED NORMALLY *")
Path("calculation.out").write_text("\\n".join(lines) + "\\n")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


def mopac_config(program, **overrides):
    values = dict(method="PM7", basis="none", nprocs=1)
    values.update(overrides)
    return config("mopac", program, **values)


@pytest.mark.parametrize("method", ["PM7", "PM6", "PM3", "AM1"])
def test_mopac_single_point(tmp_path, water, fake_mopac, method):
    water.positions += [2.0, -3.0, 4.0]
    water.set_initial_charges([0.3, -0.1, -0.2])
    water.set_initial_magnetic_moments([1, 0, 0])
    original = water.copy()
    result = run_single_point(
        water, tmp_path / "run with spaces",
        mopac_config(fake_mopac, method=method, charge=1, multiplicity=2),
    )
    lines = (result.output_dir / "calculation.mop").read_text().splitlines()
    assert lines[0].split() == [method, "1SCF", "XYZ", "CHARGE=1", "UHF", "DOUBLET"]
    for symbol, position, line in zip(water.get_chemical_symbols(), water.positions, lines[3:]):
        words = line.split()
        assert words[0] == symbol
        assert [float(words[i]) for i in (1, 3, 5)] == pytest.approx(position)
        assert [words[i] for i in (2, 4, 6)] == ["0", "0", "0"]
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["calculation.mop"], "threads": ["1"] * 3,
    }
    assert result.energy_ev == pytest.approx(-31.74841 * kcal / mol)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["mopac_version"] == "23.2.6"
    assert metadata["mopac_energy_quantity"] == "heat_of_formation"
    assert water.positions == pytest.approx(original.positions)
    assert water.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert water.get_initial_magnetic_moments() == pytest.approx(original.get_initial_magnetic_moments())
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-output", "did not produce"),
    ("missing-termination", "normal termination"), ("unconverged", "SCF convergence"),
    ("missing-energy", "final heat"), ("duplicate-energy", "final heat"),
    ("invalid", "invalid heat"), ("nan", "finite heat"), ("old-version", "version 22"),
    ("wrong-method", "requested calculation"), ("wrong-charge", "requested calculation"),
    ("wrong-task", "requested calculation"), ("wrong-spin", "spin state"),
])
def test_mopac_failures(tmp_path, molecule, fake_mopac, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_MOPAC_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, mopac_config(fake_mopac, charge=1, multiplicity=2))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"basis": "STO-3G"}, {"nprocs": 2},
    {"multiplicity": 3}, {"charge": 0, "multiplicity": 2},
])
def test_mopac_invalid_settings(tmp_path, molecule, fake_mopac, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", mopac_config(fake_mopac, **overrides))
    assert not (tmp_path / "run").exists()


def test_mopac_cli(tmp_path, molecule, fake_mopac, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "mopac", "--executable", fake_mopac, "--method", "PM7",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions,charge,multiplicity,expected", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, 1, -31.74841),
    ("H", [[0, 0, 0]], 0, 2, 52.10200),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 1, 2, 217.10127),
])
def test_installed_mopac(tmp_path, symbols, positions, charge, multiplicity, expected):
    program = os.environ.get("ASE_WORKFLOWS_MOPAC_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_MOPAC_EXECUTABLE to run MOPAC integration tests")
    atoms = Atoms(symbols, positions=positions)
    result = run_single_point(atoms, tmp_path / "run", mopac_config(program, charge=charge, multiplicity=multiplicity))
    assert result.energy_ev / (kcal / mol) == pytest.approx(expected, abs=1e-2)
    assert json.loads(result.metadata.read_text())["mopac_version"]


@pytest.fixture
def fake_castep(tmp_path):
    path = tmp_path / "fake castep"
    script = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_CASTEP_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(1)
if mode == "missing-output":
    sys.exit(0)
if mode == "sample":
    Path("calculation.castep").write_text(Path(os.environ["FAKE_CASTEP_SAMPLE"]).read_text())
    sys.exit(0)
lines = [
    " | Welcome to Academic Release CASTEP version 23.1 |",
    " number of  electrons : " + ("3.000" if mode == "odd-electrons" else "2.000"),
    " treating system as non-spin-polarized",
    " SCF loop      Energy           Energy gain       Timer   <-- SCF",
]
for i, gain in enumerate(("1e-2", "1e-6", "2e-6", "3e-6"), 1):
    if mode == "before-window" and i == 2:
        gain = "1e-4"
    if mode == "missing-step" and i == 3:
        continue
    if mode == "unconverged" and i == 4:
        gain = "1e-4"
    if mode == "wide-window" and i >= 3:
        gain = "9e-6"
    lines.append(f" {i} -1.2500000E+00 {gain} 1.0 <-- SCF")
if mode == "failure-warning":
    lines.append("SCF cycles performed but system has not reached the groundstate")
if mode != "missing-energy":
    energy = "nan" if mode == "nan" else "-1.250000"
    lines.append(f"Final energy = {energy} eV")
if mode != "missing-completion":
    lines.append("Finalisation time   = 0.1 s")
Path("calculation.castep").write_text("\\n".join(lines) + "\\n")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


def castep_config(program, **overrides):
    values = dict(method="PBE", basis="plane-wave", nprocs=1,
                  castep_vacuum=5.0, castep_cutoff=500.0)
    values.update(overrides)
    return config("castep", program, **values)


def test_castep_single_point(tmp_path, water, fake_castep):
    water.positions += [2.0, -3.0, 4.0]
    original = water.copy()
    result = run_single_point(water, tmp_path / "run with spaces", castep_config(fake_castep))
    cell_text = (result.output_dir / "calculation.cell").read_text()
    assert "%block species_pot\nC19\n%endblock species_pot" in cell_text
    assert "kpoint_mp_grid : 1 1 1" in cell_text
    generated = read(result.output_dir / "calculation.cell", format="castep-cell")
    assert generated.positions == pytest.approx(original.positions - original.positions.min(axis=0) + 5)
    assert generated.cell.lengths() == pytest.approx(
        original.positions.max(axis=0) - original.positions.min(axis=0) + 10
    )
    param = (result.output_dir / "calculation.param").read_text()
    assert "fix_occupancy : true" in param and "cut_off_energy : 500 eV" in param
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["calculation"], "threads": ["1"] * 3,
    }
    assert result.energy_ev == pytest.approx(-1.25)
    assert json.loads(result.metadata.read_text())["castep_version"] == "23.1"
    assert water.positions == pytest.approx(original.positions)
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-output", "did not produce"),
    ("missing-completion", "completion"), ("missing-energy", "final energy"),
    ("unconverged", "converge"), ("wide-window", "converge"), ("missing-step", "converge"),
    ("failure-warning", "converge"),
    ("odd-electrons", "electron count"), ("nan", "finite energy"),
])
def test_castep_failures(tmp_path, molecule, fake_castep, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_CASTEP_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, castep_config(fake_castep))
    assert not (output / "metadata.json").exists()


def test_castep_convergence_uses_last_three_energies(tmp_path, molecule, fake_castep, monkeypatch):
    monkeypatch.setenv("FAKE_CASTEP_MODE", "before-window")
    result = run_single_point(molecule, tmp_path / "run", castep_config(fake_castep))
    assert result.energy_ev == pytest.approx(-1.25)


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "grid"}, {"nprocs": 2}, {"charge": 2},
    {"charge": 1, "multiplicity": 2}, {"castep_vacuum": None},
    {"castep_vacuum": 1e16}, {"castep_cutoff": 0}, {"castep_cutoff": float("nan")},
])
def test_castep_invalid_settings(tmp_path, molecule, fake_castep, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", castep_config(fake_castep, **overrides))
    assert not (tmp_path / "run").exists()


def test_castep_options_rejected_for_other_engines(tmp_path, molecule):
    with pytest.raises(ValueError, match="CASTEP-specific"):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable, castep_cutoff=500))


def test_castep_ase_reference_output(tmp_path, molecule, fake_castep, monkeypatch):
    sample = Path(ase.__file__).parent / "test" / "testdata" / "castep" / "md.castep"
    if not sample.is_file():
        pytest.skip("ASE reference output is not installed")
    text = sample.read_text()
    loops = list(re.finditer(r"(?m)^.*SCF loop\s+Energy.*<-- SCF\s*$", text))
    sample = tmp_path / "sample.castep"
    sample.write_text(text[:loops[0].start()] + text[loops[-1].start():])
    monkeypatch.setenv("FAKE_CASTEP_MODE", "sample")
    monkeypatch.setenv("FAKE_CASTEP_SAMPLE", str(sample))
    result = run_single_point(molecule, tmp_path / "run", castep_config(fake_castep))
    assert result.energy_ev == pytest.approx(-1351.294716003)


def test_castep_cli(tmp_path, molecule, fake_castep, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "castep", "--executable", fake_castep, "--method", "PBE",
                 "--basis", "plane-wave", "--charge", "0", "--multiplicity", "1",
                 "--castep-vacuum", "5", "--castep-cutoff", "500"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]]),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]]),
])
def test_installed_castep(tmp_path, symbols, positions):
    program = os.environ.get("ASE_WORKFLOWS_CASTEP_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_CASTEP_EXECUTABLE to run CASTEP integration tests")
    result = run_single_point(Atoms(symbols, positions=positions), tmp_path / "run", castep_config(program))
    assert math.isfinite(result.energy_ev)
    assert json.loads(result.metadata.read_text())["castep_version"]


@pytest.fixture
def fake_aims(tmp_path):
    path = tmp_path / "fake aims"
    script = """\
import json
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_AIMS_MODE", "")
Path("arguments.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(7)
if mode == "sample-output":
    print("  FHI-aims version : 241121")
    print(Path(os.environ["FAKE_AIMS_SAMPLE"]).read_text())
    sys.exit(0)
if mode == "old-version":
    print("  Invoking FHI-aims ...\\n  Version 090214")
elif mode != "missing-version":
    print("  FHI-aims version : 241121")
print("  | Total energy uncorrected      : -100.0 eV")
if mode != "unconverged":
    print("  Self-consistency cycle converged.")
energy = "NaN" if mode == "nan" else "invalid" if mode == "invalid" else "-101.2500000000"
if mode != "missing-energy":
    print(f"  | Total energy uncorrected      : {energy} eV")
if mode != "missing-termination":
    print("  Have a nice day.")
if mode == "late-error":
    print("\\n" * 6 + "Error after completion")
"""
    path.write_text(f"#!{sys.executable}\n" + script)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def aims_species(tmp_path):
    directory = tmp_path / "species defaults"
    directory.mkdir()
    for symbol, number in (("H", 1), ("O", 8)):
        (directory / f"{number:02}_{symbol}_default").write_text(
            f"# test species\nspecies {symbol}\n nucleus {number}\n"
            " valence 1 s 1.0\n"
        )
    return str(directory)


def aims_config(program, species_dir, **overrides):
    values = dict(method="PBE", basis="numeric", nprocs=1, aims_species_dir=species_dir)
    values.update(overrides)
    return config("aims", program, **values)


def test_aims_single_point(tmp_path, water, fake_aims, aims_species):
    water.positions += [5.0, -3.0, 2.0]
    water.set_cell([[3, 0, 0], [1, 4, 0], [0, 0, 5]])
    water.set_initial_charges([0.3, -0.1, -0.2])
    water.set_initial_magnetic_moments([2, 1, 1])
    water.set_velocities([[1, 2, 3]] * len(water))
    original = water.copy()
    result = run_single_point(water, tmp_path / "run with spaces", aims_config(fake_aims, aims_species))
    control = (result.output_dir / "control.in").read_text()
    for pattern in (r"^xc\s+pbe$", r"^spin\s+none$", r"^charge\s+0$",
                    r"^relativistic\s+atomic_zora scalar$", r"^occupation_type\s+integer$",
                    r"^sc_iter_limit\s+100$", r"^\s*species\s+O$", r"^\s*species\s+H$"):
        assert re.search(pattern, control, re.M)
    geometry = (result.output_dir / "geometry.in").read_text()
    assert "initial_charge" not in geometry and "initial_moment" not in geometry
    assert "velocity" not in geometry and "lattice_vector" not in geometry
    recorded = read(result.output_dir / "geometry.in", format="aims")
    assert recorded.get_chemical_symbols() == ["O", "H", "H"]
    assert recorded.positions == pytest.approx(original.positions)
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": [], "threads": ["1"] * 3,
    }
    assert result.energy_ev == pytest.approx(-101.25)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["aims_version"] == "241121"
    assert metadata["settings"]["aims_species_dir"] == aims_species
    assert water.positions == pytest.approx(original.positions)
    assert water.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert water.get_initial_magnetic_moments() == pytest.approx(original.get_initial_magnetic_moments())
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-termination", "normal termination"),
    ("late-error", "normal termination"), ("unconverged", "SCF convergence"),
    ("missing-energy", "final total energy"), ("invalid", "invalid energy"),
    ("nan", "finite energy"), ("missing-version", "version"),
])
def test_aims_failures(tmp_path, molecule, fake_aims, aims_species, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_AIMS_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, aims_config(fake_aims, aims_species))
    assert not (output / "metadata.json").exists()


def test_aims_older_version_header(tmp_path, molecule, fake_aims, aims_species, monkeypatch):
    monkeypatch.setenv("FAKE_AIMS_MODE", "old-version")
    result = run_single_point(molecule, tmp_path / "run", aims_config(fake_aims, aims_species))
    assert json.loads(result.metadata.read_text())["aims_version"] == "090214"


def test_aims_ase_reference_output(tmp_path, water, fake_aims, aims_species, monkeypatch):
    sample = Path(ase.__file__).parent / "test" / "testdata" / "aims" / "singlepoint.out"
    if not sample.is_file():
        pytest.skip("ASE reference output is not installed")
    monkeypatch.setenv("FAKE_AIMS_MODE", "sample-output")
    monkeypatch.setenv("FAKE_AIMS_SAMPLE", str(sample))
    result = run_single_point(water, tmp_path / "run", aims_config(fake_aims, aims_species))
    assert result.energy_ev == pytest.approx(read(sample, format="aims-output").get_potential_energy())


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "grid"}, {"nprocs": 2}, {"charge": 2},
    {"charge": 1, "multiplicity": 2}, {"aims_species_dir": None},
    {"aims_species_dir": "/missing-species"},
])
def test_aims_invalid_settings(tmp_path, molecule, fake_aims, aims_species, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", aims_config(fake_aims, aims_species, **overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("content", [
    "species O\nnucleus 1\n", "species H\nnucleus 8\n",
    "species H\nnucleus 1\nspecies O\n", "species H\nnucleus 1\nspin collinear\n",
    "species H\nnucleus nan\n", "species H\n",
])
def test_aims_invalid_species(tmp_path, molecule, fake_aims, aims_species, content):
    (Path(aims_species) / "01_H_default").write_text(content)
    with pytest.raises(ValueError, match="species file"):
        run_single_point(molecule, tmp_path / "run", aims_config(fake_aims, aims_species))
    assert not (tmp_path / "run").exists()


def test_aims_options_rejected_for_other_engines(tmp_path, molecule, aims_species):
    with pytest.raises(ValueError, match="FHI-aims-specific"):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable, aims_species_dir=aims_species))


def test_aims_cli(tmp_path, molecule, fake_aims, aims_species, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "aims", "--executable", fake_aims, "--method", "PBE",
                 "--basis", "numeric", "--charge", "0", "--multiplicity", "1",
                 "--aims-species-dir", aims_species]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]]),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]]),
])
def test_installed_aims(tmp_path, symbols, positions):
    program = os.environ.get("ASE_WORKFLOWS_AIMS_EXECUTABLE")
    species_dir = os.environ.get("ASE_WORKFLOWS_AIMS_SPECIES_DIR")
    if not program or not species_dir:
        pytest.skip("Set ASE_WORKFLOWS_AIMS_EXECUTABLE and ASE_WORKFLOWS_AIMS_SPECIES_DIR")
    atoms = Atoms(symbols, positions=positions)
    result = run_single_point(atoms, tmp_path / "run", aims_config(program, species_dir))
    assert math.isfinite(result.energy_ev)
    assert json.loads(result.metadata.read_text())["aims_version"]
    assert atoms.positions.tolist() == positions and atoms.calc is None


@pytest.fixture
def abinit_pseudos(tmp_path):
    pseudos = {}
    for symbol, number, valence in (("H", 1, 1), ("O", 8, 6)):
        path = tmp_path / f"{symbol}.psp8"
        path.write_text(f"{symbol} test\n{number}.0 {valence}.0 170501\n"
                        "8 11 1 4 300 0\n0 0 0\n2 1 0\n1 1\n")
        pseudos[symbol] = str(path)
    return pseudos


def abinit_config(program, pseudos, **overrides):
    values = dict(method="PBE", basis="plane-wave", nprocs=1,
                  abinit_vacuum=5.0, abinit_cutoff=20.0,
                  abinit_pseudopotentials=pseudos)
    values.update(overrides)
    return config("abinit", program, **values)


@pytest.mark.parametrize("charge", [0, -2])
def test_abinit_single_point(tmp_path, water, fake_abinit, abinit_pseudos, charge):
    water.positions += [5.0, -3.0, 2.0]
    water.set_cell([[3, 0, 0], [1, 4, 0], [0, 0, 5]])
    water.set_initial_magnetic_moments([2, 1, 1])
    original = water.copy()
    result = run_single_point(
        water, tmp_path / "run with spaces",
        abinit_config(fake_abinit, abinit_pseudos, charge=charge),
    )
    content = (result.output_dir / "abinit.abi").read_text()
    assert f"charge {charge}" in content
    assert "ecut 20\n" in content and "ixc 11" in content
    assert "nsppol 1" in content and "nsym 1" in content and "kpt 0 0 0" in content
    assert 'pseudos "pseudo/H.psp8,pseudo/O.psp8"' in content
    assert "znucl 1 8" in content and "typat 2 1 1" in content
    recorded = read(result.output_dir / "abinit.abi", format="abinit-in")
    assert recorded.get_chemical_symbols() == ["O", "H", "H"]
    assert recorded.cell.lengths() == pytest.approx([10, 11.52, 10.59])
    assert recorded.positions == pytest.approx(original.positions - original.positions.min(axis=0) + 5)
    for symbol, source in abinit_pseudos.items():
        assert (result.output_dir / "pseudo" / f"{symbol}.psp8").read_bytes() == Path(source).read_bytes()
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["abinit.abi"], "threads": ["1"] * 3,
    }
    assert result.energy_ev == pytest.approx(-1.2345678901 * Hartree)
    assert json.loads(result.metadata.read_text())["abinit_version"] == "10.0.3"
    assert water.positions == pytest.approx(original.positions)
    assert water.cell.array == pytest.approx(original.cell.array)
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-output", "did not produce output"),
    ("missing-completion", "normal completion"), ("unconverged", "SCF convergence"),
    ("missing-energy", "one total energy"), ("duplicate-energy", "one total energy"),
    ("invalid", "invalid energy"), ("nan", "finite energy"), ("missing-version", "version"),
])
def test_abinit_failures(tmp_path, molecule, fake_abinit, abinit_pseudos, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_ABINIT_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, abinit_config(fake_abinit, {"H": abinit_pseudos["H"]}))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "grid"}, {"nprocs": 2}, {"charge": 1, "multiplicity": 2},
    {"abinit_vacuum": None}, {"abinit_vacuum": float("inf")}, {"abinit_vacuum": 1e16},
    {"abinit_cutoff": 0}, {"abinit_cutoff": float("nan")},
    {"abinit_pseudopotentials": {}}, {"abinit_pseudopotentials": {"H": "/missing.psp8"}},
    {"charge": 2},
])
def test_abinit_invalid_settings(tmp_path, molecule, fake_abinit, abinit_pseudos, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run",
                         abinit_config(fake_abinit, {"H": abinit_pseudos["H"]}, **overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("header", [
    "H\n8 6\n8\n0\n0\n0\n", "H\n1 1\n8\n0\n0\n2\n",
    "H\n1 nan\n8\n0\n0\n0\n", "H\n1 1\n7\n0\n0\n0\n", "truncated\n",
])
def test_abinit_rejects_bad_psp8(tmp_path, molecule, fake_abinit, abinit_pseudos, header):
    Path(abinit_pseudos["H"]).write_text(header)
    with pytest.raises(ValueError, match="PSP8"):
        run_single_point(molecule, tmp_path / "run", abinit_config(fake_abinit, {"H": abinit_pseudos["H"]}))
    assert not (tmp_path / "run").exists()


def test_abinit_options_rejected_for_other_engines(tmp_path, molecule):
    with pytest.raises(ValueError, match="ABINIT-specific"):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable, abinit_cutoff=20))


def test_abinit_cli(tmp_path, molecule, fake_abinit, abinit_pseudos, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "abinit", "--executable", fake_abinit, "--method", "PBE",
            "--basis", "plane-wave", "--charge", "0", "--multiplicity", "1",
            "--abinit-vacuum", "5", "--abinit-cutoff", "20",
            "--abinit-pseudopotential", "H", abinit_pseudos["H"]]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out
    assert main(args + ["--abinit-pseudopotential", "H", abinit_pseudos["H"]]) == 1
    assert "only once" in capsys.readouterr().err


@pytest.mark.parametrize("symbols,positions,charge", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 0),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 2),
])
def test_installed_abinit(tmp_path, symbols, positions, charge):
    program = os.environ.get("ASE_WORKFLOWS_ABINIT_EXECUTABLE")
    pseudo_dir = os.environ.get("ASE_WORKFLOWS_ABINIT_PSEUDOS")
    if not program or not pseudo_dir:
        pytest.skip("Set ASE_WORKFLOWS_ABINIT_EXECUTABLE and ASE_WORKFLOWS_ABINIT_PSEUDOS")
    atoms = Atoms(symbols, positions=positions)
    pseudos = {symbol: str(Path(pseudo_dir) / f"{symbol}.psp8") for symbol in set(atoms.get_chemical_symbols())}
    result = run_single_point(atoms, tmp_path / "run", abinit_config(program, pseudos, charge=charge))
    assert math.isfinite(result.energy_ev)
    assert json.loads(result.metadata.read_text())["abinit_version"]
    assert atoms.positions.tolist() == positions and atoms.calc is None


@pytest.fixture
def espresso_pseudos(tmp_path):
    pseudos = {}
    for symbol, valence in (("H", 1), ("O", 6)):
        path = tmp_path / f"{symbol}.upf"
        path.write_text(f'<UPF version="2.0.1"><PP_HEADER element="{symbol}" '
                        f'z_valence="{valence}" has_so="false"/></UPF>')
        pseudos[symbol] = str(path)
    return pseudos


def espresso_config(program, pseudos, **overrides):
    values = dict(method="PBE", basis="plane-wave", espresso_vacuum=6.0,
                  espresso_ecutwfc=50.0, espresso_ecutrho=400.0,
                  espresso_pseudopotentials=pseudos)
    values.update(overrides)
    return config("espresso", program, **values)


@pytest.mark.parametrize("charge,multiplicity", [(0, 1), (1, 2)])
def test_espresso_single_point(tmp_path, molecule, fake_espresso, espresso_pseudos, charge, multiplicity):
    molecule.positions += [5.0, -3.0, 2.0]
    original = molecule.positions.copy()
    result = run_single_point(
        molecule, tmp_path / "run with spaces",
        espresso_config(fake_espresso, {"H": espresso_pseudos["H"]},
                        charge=charge, multiplicity=multiplicity),
    )
    content = (result.output_dir / "espresso.pwi").read_text().lower()
    assert "ecutwfc" in content and "50.0" in content
    assert "ecutrho" in content and "400.0" in content
    assert re.search(r"tot_charge\s*=\s*" + str(charge), content)
    assert re.search(r"nspin\s*=\s*" + ("2" if multiplicity > 1 else "1"), content)
    if multiplicity > 1:
        assert re.search(r"tot_magnetization\s*=\s*1", content)
    assert "k_points gamma" in content
    recorded = read(result.output_dir / "espresso.pwi", format="espresso-in")
    assert recorded.cell.lengths() == pytest.approx([12, 12, 12.74])
    assert recorded.positions[0] == pytest.approx([6, 6, 6])
    assert (result.output_dir / "pseudo" / "H.UPF").read_text() == Path(espresso_pseudos["H"]).read_text()
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["-in", "espresso.pwi"], "threads": ["2"] * 3,
    }
    assert result.energy_ev == pytest.approx(-2.2 * Rydberg)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["espresso_version"] == "7.6"
    assert "dftb_slako_dir" not in metadata["settings"]
    assert molecule.positions == pytest.approx(original)
    assert molecule.calc is None


def test_espresso_charged_multielement_input(tmp_path, water, fake_espresso, espresso_pseudos):
    result = run_single_point(
        water, tmp_path / "run",
        espresso_config(fake_espresso, espresso_pseudos, charge=-1, multiplicity=2),
    )
    content = (result.output_dir / "espresso.pwi").read_text()
    assert "H.UPF" in content and "O.UPF" in content
    assert len(list((result.output_dir / "pseudo").iterdir())) == 2
    assert read(result.output_dir / "espresso.pwi", format="espresso-in").get_chemical_symbols() == ["O", "H", "H"]


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-version", "version"), ("unconverged", "convergence"),
    ("missing-convergence", "convergence"), ("missing-energy", "one total energy"),
    ("duplicate-energy", "one total energy"), ("invalid", "invalid energy"),
    ("nan", "finite energy"), ("missing-termination", "normal termination"),
])
def test_espresso_failures_are_reported(tmp_path, molecule, fake_espresso, espresso_pseudos, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_ESPRESSO_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, espresso_config(fake_espresso, {"H": espresso_pseudos["H"]}))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "grid"}, {"espresso_vacuum": None},
    {"espresso_vacuum": float("inf")}, {"espresso_ecutwfc": 0},
    {"espresso_ecutrho": float("nan")}, {"espresso_pseudopotentials": {}},
    {"espresso_pseudopotentials": {"H": "/missing.upf"}},
])
def test_espresso_invalid_settings_are_rejected(tmp_path, molecule, fake_espresso, espresso_pseudos, overrides):
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        run_single_point(molecule, output, espresso_config(fake_espresso, {"H": espresso_pseudos["H"]}, **overrides))
    assert not output.exists()


def test_espresso_mismatched_upf_is_rejected(tmp_path, molecule, fake_espresso, espresso_pseudos):
    with pytest.raises(ValueError, match="Invalid UPF 2"):
        run_single_point(molecule, tmp_path / "run", espresso_config(fake_espresso, {"H": espresso_pseudos["O"]}))


@pytest.mark.parametrize("contents", [
    "not UPF",
    '<UPF version="1.0"><PP_HEADER element="H" z_valence="1"/></UPF>',
    '<UPF version="2.0.1"><PP_HEADER element="H" z_valence="1" has_so="true"/></UPF>',
    '<UPF version="2.0.1"><PP_HEADER element="H" z_valence="nan"/></UPF>',
])
def test_espresso_invalid_upf_is_rejected(tmp_path, molecule, fake_espresso, espresso_pseudos, contents):
    Path(espresso_pseudos["H"]).write_text(contents)
    with pytest.raises(ValueError, match="Invalid UPF 2"):
        run_single_point(molecule, tmp_path / "run", espresso_config(fake_espresso, {"H": espresso_pseudos["H"]}))


def test_espresso_rejects_impossible_valence_spin(tmp_path, molecule, fake_espresso, espresso_pseudos):
    with pytest.raises(ValueError, match="valence electrons"):
        run_single_point(molecule, tmp_path / "run", espresso_config(
            fake_espresso, {"H": espresso_pseudos["H"]}, charge=2, multiplicity=1))


def test_espresso_rejects_wrong_reported_spin(tmp_path, molecule, fake_espresso, espresso_pseudos, monkeypatch):
    monkeypatch.setenv("FAKE_ESPRESSO_MODE", "wrong-spin")
    with pytest.raises(RuntimeError, match="spin projection"):
        run_single_point(molecule, tmp_path / "run", espresso_config(
            fake_espresso, {"H": espresso_pseudos["H"]}, charge=1, multiplicity=2))


def test_espresso_cli(tmp_path, fake_espresso, espresso_pseudos, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "espresso", "--executable", fake_espresso, "--method", "PBE",
            "--basis", "plane-wave", "--charge", "0", "--multiplicity", "1",
            "--espresso-vacuum", "6", "--espresso-ecutwfc", "50", "--espresso-ecutrho", "400",
            "--espresso-pseudopotential", "H", espresso_pseudos["H"]]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions,charge,multiplicity", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, 1),
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 1, 2),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 0, 1),
    ("O2", [[0, 0, 0], [0, 0, 1.21]], 0, 3),
])
def test_installed_espresso(tmp_path, symbols, positions, charge, multiplicity):
    program = os.environ.get("ASE_WORKFLOWS_ESPRESSO_EXECUTABLE")
    directory = os.environ.get("ASE_WORKFLOWS_ESPRESSO_PSEUDOS")
    if not program or not directory:
        pytest.skip("Set ASE_WORKFLOWS_ESPRESSO_EXECUTABLE and ASE_WORKFLOWS_ESPRESSO_PSEUDOS")
    atoms = Atoms(symbols, positions=positions)
    pseudos = {symbol: str(Path(directory) / f"{symbol}.UPF") for symbol in set(atoms.get_chemical_symbols())}
    result = run_single_point(
        atoms, tmp_path / "run with spaces",
        espresso_config(program, pseudos, espresso_vacuum=4, charge=charge, multiplicity=multiplicity, nprocs=1),
    )
    assert math.isfinite(result.energy_ev)
    assert "convergence has been achieved" in (result.output_dir / "espresso.pwo").read_text()
    parsed = read(result.output_dir / "espresso.pwo", format="espresso-out")
    assert result.energy_ev == pytest.approx(parsed.get_potential_energy(), abs=1e-4)
    assert json.loads(result.metadata.read_text())["espresso_version"]


@pytest.fixture
def fake_dftb(tmp_path):
    path = tmp_path / "fake dftb+"
    path.write_text(f"#!{sys.executable}\n" + FAKE_DFTB)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_slakos(tmp_path):
    directory = tmp_path / "parameter set"
    directory.mkdir()
    for pair in ("H-H", "H-O", "O-H", "O-O"):
        (directory / f"{pair}.skf").write_text(f"fake {pair} parameters")
    return str(directory)


@pytest.fixture
def fake_vasp(tmp_path, monkeypatch):
    pseudopotentials = tmp_path / "pseudopotentials" / "potpaw_PBE"
    for symbol, setup, valence in (("H", "", 1), ("O", "", 6), ("Na", "", 1), ("Na", "_pv", 7)):
        directory = pseudopotentials / (symbol + setup)
        directory.mkdir(parents=True)
        (directory / "POTCAR").write_text(
            f"TITEL = PAW_PBE {symbol}{setup} test\nline 1\nline 2\nline 3\n"
            f"parameters; ZVAL = {valence}.0\n"
        )
    monkeypatch.setenv("VASP_PP_PATH", str(pseudopotentials.parent))
    monkeypatch.delenv("VASP_PP_VERSION", raising=False)
    path = tmp_path / "fake vasp"
    path.write_text(f"#!{sys.executable}\n" + FAKE_VASP)
    path.chmod(0o755)
    return str(path)


def vasp_config(program, **overrides):
    values = dict(method="PBE", basis="plane-wave", vasp_vacuum=6.0,
                  vasp_cutoff=400.0, vasp_setups="minimal")
    values.update(overrides)
    return config("vasp", program, **values)


@pytest.mark.parametrize("charge,multiplicity", [(0, 1), (1, 2)])
def test_vasp_single_point(tmp_path, molecule, fake_vasp, monkeypatch, charge, multiplicity):
    molecule.positions += [5.0, -3.0, 2.0]
    original_positions = molecule.positions.copy()
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(
        molecule, tmp_path / "run with spaces",
        vasp_config(fake_vasp, charge=charge, multiplicity=multiplicity),
    )
    incar = (result.output_dir / "INCAR").read_text().upper()
    assert re.search(r"ENCUT\s*=\s*400", incar)
    assert re.search(r"ISPIN\s*=\s*" + str(1 if multiplicity == 1 else 2), incar)
    if multiplicity == 2:
        assert re.search(r"NUPDOWN\s*=\s*1", incar)
        assert re.search(r"NELECT\s*=\s*1", incar)
    assert re.search(r"NSW\s*=\s*0", incar)
    poscar = read_geometry(result.output_dir / "POSCAR")
    assert poscar.pbc.all()
    assert poscar.cell.lengths() == pytest.approx([12, 12, 12.74])
    assert poscar.positions[0] == pytest.approx([6, 6, 6])
    assert "Gamma" in (result.output_dir / "KPOINTS").read_text()
    assert json.loads((result.output_dir / "arguments.json").read_text())["threads"] == ["2"] * 3
    assert os.environ["OMP_NUM_THREADS"] == "97"
    assert result.energy_ev == pytest.approx(-5.05)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["vasp_version"] == "6.4.3"
    assert metadata["vasp_valence_electrons"] == 2 - charge
    assert len(metadata["vasp_pseudopotentials"]) == 1
    assert (molecule.positions == original_positions).all()
    assert molecule.calc is None


def test_vasp_multiple_species_pseudopotential_order(tmp_path, fake_vasp):
    atoms = Atoms("HOH", positions=[[0, 0, 0], [0, 0, 0.96], [0, 0.8, 1.5]])
    result = run_single_point(atoms, tmp_path / "run", vasp_config(fake_vasp))
    metadata = json.loads(result.metadata.read_text())
    assert metadata["vasp_valence_electrons"] == 8
    assert [Path(path).parent.name for path in metadata["vasp_pseudopotentials"]] == ["H", "O"]
    assert read_geometry(result.output_dir / "POSCAR").get_chemical_symbols() == ["H", "H", "O"]


def test_vasp_triplet_oxygen_input(tmp_path, fake_vasp):
    atoms = Atoms("O2", positions=[[0, 0, 0], [0, 0, 1.21]])
    result = run_single_point(atoms, tmp_path / "run", vasp_config(fake_vasp, multiplicity=3))
    incar = (result.output_dir / "INCAR").read_text().upper()
    assert re.search(r"NUPDOWN\s*=\s*2", incar)
    assert re.search(r"NELECT\s*=\s*12", incar)
    assert re.search(r"ISPIN\s*=\s*2", incar)
    assert json.loads(result.metadata.read_text())["vasp_valence_electrons"] == 12


@pytest.mark.parametrize("setup,folder,valence", [("minimal", "Na", 1), ("recommended", "Na_pv", 7)])
def test_vasp_selected_setup(tmp_path, fake_vasp, setup, folder, valence):
    atoms = Atoms("Na", positions=[[0, 0, 0]])
    result = run_single_point(atoms, tmp_path / "run", vasp_config(fake_vasp, multiplicity=2, vasp_setups=setup))
    metadata = json.loads(result.metadata.read_text())
    assert Path(metadata["vasp_pseudopotentials"][0]).parent.name == folder
    assert metadata["vasp_valence_electrons"] == valence


def test_vasp_versioned_pseudopotential_directory(tmp_path, molecule, fake_vasp, monkeypatch):
    root = tmp_path / "pseudopotentials"
    (root / "potpaw_PBE.54").symlink_to(root / "potpaw_PBE", target_is_directory=True)
    monkeypatch.setenv("VASP_PP_VERSION", "54")
    result = run_single_point(molecule, tmp_path / "run", vasp_config(fake_vasp))
    metadata = json.loads(result.metadata.read_text())
    assert "potpaw_PBE.54" in Path(metadata["vasp_pseudopotentials"][0]).parts


@pytest.mark.parametrize("mode,message", [
    ("failure", "returned an error: 7"),
    ("missing-xml", "vasprun.xml"),
    ("old-version", "VASP 6 is required"),
    ("missing-termination", "normal termination"),
    ("unconverged", "SCF convergence"),
    ("missing-convergence", "SCF convergence"),
    ("nan", "finite energy"),
])
def test_vasp_failure_does_not_report_success(tmp_path, molecule, fake_vasp, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_VASP_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="VASP worker failed"):
        run_single_point(molecule, output, vasp_config(fake_vasp))
    assert message in (output / "vasp-worker.log").read_text()
    if mode == "failure":
        assert "simulated VASP failure" in (output / "vasp.out").read_text()
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"basis": "none"}, {"vasp_vacuum": None},
    {"vasp_vacuum": float("nan")}, {"vasp_vacuum": 1e308},
    {"vasp_cutoff": None}, {"vasp_cutoff": 0}, {"vasp_cutoff": 1e-8}, {"vasp_cutoff": True},
    {"vasp_setups": None}, {"vasp_setups": "unknown"},
])
def test_vasp_invalid_settings_do_not_create_output(tmp_path, molecule, fake_vasp, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", vasp_config(fake_vasp, **overrides))
    assert not (tmp_path / "run").exists()


def test_vasp_settings_rejected_by_other_engines(tmp_path, molecule):
    with pytest.raises(ValueError, match="only be used"):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable, vasp_vacuum=6))


def test_vasp_incompatible_valence_electrons_are_rejected(tmp_path, fake_vasp):
    atoms = Atoms("H", positions=[[0, 0, 0]])
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="VASP worker failed"):
        run_single_point(atoms, output, vasp_config(fake_vasp, charge=1, multiplicity=1))
    assert "positive integer number of valence electrons" in (output / "vasp-worker.log").read_text()
    assert not (output / "OUTCAR").exists()
    assert not (output / "metadata.json").exists()


def test_vasp_valence_spin_mismatch_is_rejected(tmp_path, molecule, fake_vasp):
    potcar = tmp_path / "pseudopotentials" / "potpaw_PBE" / "H" / "POTCAR"
    potcar.write_text(potcar.read_text().replace("ZVAL = 1.0", "ZVAL = 0.5"))
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="VASP worker failed"):
        run_single_point(molecule, output, vasp_config(fake_vasp))
    assert "inconsistent with the VASP valence electrons" in (output / "vasp-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_vasp_wrong_pseudopotential_element_is_rejected(tmp_path, molecule, fake_vasp):
    potcar = tmp_path / "pseudopotentials" / "potpaw_PBE" / "H" / "POTCAR"
    potcar.write_text(potcar.read_text().replace("PAW_PBE H ", "PAW_PBE O "))
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="VASP worker failed"):
        run_single_point(molecule, output, vasp_config(fake_vasp))
    assert "pseudopotential does not match H" in (output / "vasp-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_vasp_compressed_pseudopotential_is_rejected(tmp_path, molecule, fake_vasp):
    potcar = tmp_path / "pseudopotentials" / "potpaw_PBE" / "H" / "POTCAR"
    potcar.rename(potcar.with_name("POTCAR.Z"))
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="VASP worker failed"):
        run_single_point(molecule, output, vasp_config(fake_vasp))
    assert "must be uncompressed" in (output / "vasp-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_vasp_missing_pseudopotential_is_reported(tmp_path, molecule, fake_vasp, monkeypatch):
    monkeypatch.setenv("VASP_PP_PATH", str(tmp_path / "missing"))
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="VASP worker failed"):
        run_single_point(molecule, output, vasp_config(fake_vasp))
    assert "VASP_PP_PATH" in (output / "vasp-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_vasp_cli(tmp_path, fake_vasp, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "vasp", "--executable", fake_vasp, "--method", "PBE",
            "--basis", "plane-wave", "--charge", "0", "--multiplicity", "1",
            "--vasp-vacuum", "6", "--vasp-cutoff", "400", "--vasp-setups", "minimal"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("charge,multiplicity", [(0, 1), (1, 2)])
def test_installed_vasp(tmp_path, charge, multiplicity):
    program = os.environ.get("ASE_WORKFLOWS_VASP_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_VASP_EXECUTABLE to a licensed VASP 6 executable")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    result = run_single_point(
        atoms, tmp_path / "run",
        vasp_config(program, charge=charge, multiplicity=multiplicity, nprocs=1),
    )
    assert math.isfinite(result.energy_ev)
    log = (result.output_dir / "OUTCAR").read_text(errors="replace")
    assert "aborting loop because EDIFF is reached" in log
    assert "General timing and accounting informations for this job" in log


def cp2k_config(program, **overrides):
    values = dict(method="PBE", basis="DZVP-MOLOPT-SR-GTH", cp2k_vacuum=6.0,
                  cp2k_cutoff=400.0, cp2k_potential="GTH-PBE")
    values.update(overrides)
    return config("cp2k", program, **values)


def dftb_config(program, directory, angular, **overrides):
    values = dict(method="SCC-DFTB", basis="slater-koster", dftb_slako_dir=directory,
                  dftb_max_angular_momentum=angular)
    values.update(overrides)
    return config("dftb", program, **values)


@pytest.mark.parametrize("charge", [0, 2])
def test_dftb_single_point(tmp_path, water, fake_dftb, fake_slakos, monkeypatch, charge):
    water.positions += [5.0, -3.0, 2.0]
    original = water.positions.copy()
    water.set_initial_magnetic_moments([2, -1, -1])
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(
        water, tmp_path / "run with spaces",
        dftb_config(fake_dftb, fake_slakos, {"O": "p", "H": "s"}, charge=charge),
    )
    content = (result.output_dir / "dftb_in.hsd").read_text()
    assert "Scc = Yes" in content and f"Charge = {charge}" in content
    assert 'H = "s"' in content and 'O = "p"' in content
    assert "SccTolerance = 1.0e-8" in content and "MaxSccIterations = 200" in content
    assert sorted(path.name for path in (result.output_dir / "slakos").iterdir()) == [
        "H-H.skf", "H-O.skf", "O-H.skf", "O-O.skf",
    ]
    recorded = read(result.output_dir / "geometry.gen")
    assert recorded.positions == pytest.approx(original)
    assert not recorded.pbc.any()
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": [], "threads": ["2"] * 3,
    }
    assert os.environ["OMP_NUM_THREADS"] == "97"
    assert result.energy_ev == pytest.approx(-1.1000000123 * Hartree)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["dftb_version"] == "26.1"
    assert "espresso_vacuum" not in metadata["settings"]
    assert water.positions == pytest.approx(original)
    assert water.get_initial_magnetic_moments().tolist() == [2, -1, -1]
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-version", "version"), ("unconverged", "convergence"),
    ("missing-convergence", "convergence"), ("missing-detail", "detailed output"),
    ("missing-energy", "total energy"), ("duplicate-energy", "one total energy"),
    ("invalid", "invalid energy"), ("nan", "finite energy"), ("missing-completion", "completion"),
])
def test_dftb_failures_are_reported(tmp_path, molecule, fake_dftb, fake_slakos, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_DFTB_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, dftb_config(fake_dftb, fake_slakos, {"H": "s"}))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "DFTB3"}, {"basis": "none"}, {"multiplicity": 3},
    {"dftb_slako_dir": None}, {"dftb_slako_dir": "/missing"},
    {"dftb_max_angular_momentum": None}, {"dftb_max_angular_momentum": {}},
    {"dftb_max_angular_momentum": {"H": "P"}}, {"dftb_max_angular_momentum": {"H": "s", "O": "p"}},
])
def test_dftb_invalid_settings_are_rejected(tmp_path, molecule, fake_dftb, fake_slakos, overrides):
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        run_single_point(molecule, output, dftb_config(fake_dftb, fake_slakos, {"H": "s"}, **overrides))
    assert not output.exists()


def test_dftb_missing_pair_is_rejected(tmp_path, water, fake_dftb, fake_slakos):
    (Path(fake_slakos) / "O-H.skf").unlink()
    with pytest.raises(ValueError, match="O-H.skf"):
        run_single_point(water, tmp_path / "run", dftb_config(fake_dftb, fake_slakos, {"H": "s", "O": "p"}))
    assert not (tmp_path / "run").exists()


def test_dftb_options_are_rejected_for_other_engines(tmp_path, molecule):
    with pytest.raises(ValueError, match="DFTB\\+-specific"):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable, dftb_slako_dir="test"))


def test_espresso_and_dftb_options_cannot_be_mixed(tmp_path, molecule, fake_slakos, espresso_pseudos):
    with pytest.raises(ValueError, match="Quantum ESPRESSO-specific"):
        run_single_point(molecule, tmp_path / "dftb", dftb_config(
            sys.executable, fake_slakos, {"H": "s"}, espresso_vacuum=6))
    with pytest.raises(ValueError, match="DFTB\\+-specific"):
        run_single_point(molecule, tmp_path / "espresso", espresso_config(
            sys.executable, {"H": espresso_pseudos["H"]}, dftb_slako_dir=fake_slakos))


def test_dftb_cli(tmp_path, fake_dftb, fake_slakos, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "dftb", "--executable", fake_dftb, "--method", "SCC-DFTB",
            "--basis", "slater-koster", "--charge", "0", "--multiplicity", "1",
            "--dftb-slako-dir", fake_slakos, "--dftb-angular-momentum", "H", "s"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions,charge,angular", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, {"H": "s"}),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 0, {"H": "s", "O": "p"}),
    ("H3", [[0, 0, 0], [0.87, 0, 0], [0.435, 0.753, 0]], 1, {"H": "s"}),
])
def test_installed_dftb(tmp_path, symbols, positions, charge, angular):
    program = os.environ.get("ASE_WORKFLOWS_DFTB_EXECUTABLE")
    directory = os.environ.get("ASE_WORKFLOWS_DFTB_SLAKO_DIR")
    if not program or not directory:
        pytest.skip("Set ASE_WORKFLOWS_DFTB_EXECUTABLE and ASE_WORKFLOWS_DFTB_SLAKO_DIR")
    result = run_single_point(
        Atoms(symbols, positions=positions), tmp_path / "run with spaces",
        dftb_config(program, directory, angular, charge=charge, nprocs=1),
    )
    detail = (result.output_dir / "detailed.out").read_text()
    energy = re.search(r"(?m)^\s*Total energy:\s*(\S+)\s+H\b", detail)
    total_charge = re.search(r"(?m)^\s*Total charge:\s*(\S+)", detail)
    assert energy is not None and total_charge is not None
    assert result.energy_ev / Hartree == pytest.approx(float(energy.group(1)), abs=1e-8)
    assert float(total_charge.group(1)) == pytest.approx(charge, abs=1e-6)
    assert json.loads(result.metadata.read_text())["dftb_version"]


@pytest.mark.parametrize("charge,multiplicity,uks", [(0, 1, ".FALSE."), (1, 2, ".TRUE.")])
def test_cp2k_single_point(tmp_path, molecule, fake_cp2k, monkeypatch, charge, multiplicity, uks):
    molecule.positions += [5.0, -3.0, 2.0]
    original_positions = molecule.positions.copy()
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(
        molecule, tmp_path / "run with spaces",
        cp2k_config(fake_cp2k, charge=charge, multiplicity=multiplicity),
    )
    arguments = json.loads((result.output_dir / "arguments.json").read_text())
    assert arguments == {"args": ["-i", "cp2k.inp"], "threads": ["2", "2", "2"]}
    assert os.environ["OMP_NUM_THREADS"] == "97"
    content = (result.output_dir / "cp2k.inp").read_text()
    assert f"CHARGE {charge}" in content and f"MULTIPLICITY {multiplicity}" in content
    assert f"UKS {uks}" in content
    assert "ABC [angstrom] 12 12 12.74" in content
    assert "H 6 6 6" in content and "H 6 6 6.74" in content
    assert "PERIODIC NONE" in content and "PSOLVER MT" in content
    assert "CUTOFF [Ry] 400.0" in content
    assert "BASIS_SET DZVP-MOLOPT-SR-GTH" in content and "POTENTIAL GTH-PBE" in content
    assert "&XC_FUNCTIONAL PBE" in content
    assert result.energy_ev == pytest.approx(-1.1000000123 * Hartree, abs=1e-10)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["cp2k_version"] == "CP2K version test"
    assert metadata["settings"]["cp2k_vacuum"] == 6.0
    assert (molecule.positions == original_positions).all()
    assert molecule.calc is None


def test_cp2k_legacy_energy_format(tmp_path, molecule, fake_cp2k, monkeypatch):
    monkeypatch.setenv("FAKE_CP2K_MODE", "legacy-energy")
    result = run_single_point(molecule, tmp_path / "run", cp2k_config(fake_cp2k))
    assert result.energy_ev == pytest.approx(-1.1000000123 * Hartree, abs=1e-10)


def test_cp2k_anion_multiple_elements(tmp_path, water, fake_cp2k):
    result = run_single_point(
        water, tmp_path / "run", cp2k_config(fake_cp2k, charge=-1, multiplicity=2),
    )
    content = (result.output_dir / "cp2k.inp").read_text()
    assert "CHARGE -1" in content and "MULTIPLICITY 2" in content and "UKS .TRUE." in content
    assert content.count("&KIND H\n") == 1 and content.count("&KIND O\n") == 1
    assert content.count("POTENTIAL GTH-PBE") == 2
    assert read_geometry(result.output_dir / "geometry.xyz").positions == pytest.approx(water.positions)


@pytest.mark.parametrize("mode,message", [
    ("failure", "CP2K failed"),
    ("missing-termination", "normal termination"),
    ("unconverged", "convergence"),
    ("missing-convergence", "convergence"),
    ("missing-energy", "one total energy"),
    ("duplicate-energy", "one total energy"),
    ("invalid", "invalid total energy"),
    ("nan", "finite energy"),
    ("missing-version", "version"),
])
def test_cp2k_failures_do_not_report_success(tmp_path, molecule, fake_cp2k, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_CP2K_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, cp2k_config(fake_cp2k))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"cp2k_vacuum": None}, {"cp2k_vacuum": 0},
    {"cp2k_vacuum": float("nan")}, {"cp2k_vacuum": 1e308},
    {"cp2k_cutoff": None}, {"cp2k_cutoff": -1}, {"cp2k_cutoff": True}, {"cp2k_cutoff": 10 ** 400},
    {"cp2k_potential": None}, {"cp2k_potential": "GTH-PBE\n&END"},
])
def test_cp2k_invalid_settings_do_not_create_output(tmp_path, molecule, fake_cp2k, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", cp2k_config(fake_cp2k, **overrides))
    assert not (tmp_path / "run").exists()


def test_cp2k_options_rejected_for_other_engines(tmp_path, molecule):
    with pytest.raises(ValueError, match="only be used"):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable, cp2k_vacuum=6.0))


def test_cp2k_cli(tmp_path, fake_cp2k, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "cp2k", "--executable", fake_cp2k, "--method", "PBE",
            "--basis", "DZVP-MOLOPT-SR-GTH", "--charge", "0", "--multiplicity", "1",
            "--cp2k-vacuum", "6", "--cp2k-cutoff", "400", "--cp2k-potential", "GTH-PBE"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions,charge,multiplicity,energy_hartree", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, 1, -1.161622),
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 1, 2, -0.555465),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 0, 1, -17.219628),
])
def test_installed_cp2k(tmp_path, symbols, positions, charge, multiplicity, energy_hartree):
    program = os.environ.get("ASE_WORKFLOWS_CP2K_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_CP2K_EXECUTABLE to a CP2K executable")
    atoms = Atoms(symbols, positions=positions)
    result = run_single_point(
        atoms, tmp_path / "run with spaces",
        cp2k_config(program, charge=charge, multiplicity=multiplicity, nprocs=1),
    )
    assert result.energy_ev / Hartree == pytest.approx(energy_hartree, abs=1e-3)
    log = (result.output_dir / "cp2k.log").read_text()
    assert "SCF run converged in" in log
    assert "PROGRAM ENDED AT" in log
    assert re.search(rf"(?m)^ DFT\| Charge[ \t]+{charge}[ \t]*$", log)
    assert re.search(rf"(?m)^ DFT\| Multiplicity[ \t]+{multiplicity}[ \t]*$", log)
    if multiplicity > 1:
        assert "Spin unrestricted" in log


@pytest.mark.parametrize("method,gfn", [
    ("GFN0-xTB", "0"),
    ("gfn1-xtb", "1"),
    ("GFN2-xTB", "2"),
])
def test_xtb_single_point(tmp_path, molecule, fake_xtb, monkeypatch, method, gfn):
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    molecule.set_initial_charges([0.3, 0.7])
    molecule.set_initial_magnetic_moments([0.5, 0.5])
    result = run_single_point(
        molecule, tmp_path / "run with spaces",
        config("xtb", fake_xtb, method=method, basis="none", charge=1, multiplicity=2),
    )
    arguments = json.loads((result.output_dir / "arguments.json").read_text())
    args = arguments["args"]
    assert args[args.index("--gfn") + 1] == gfn
    assert args[args.index("--chrg") + 1] == "1"
    assert args[args.index("--uhf") + 1] == "1"
    assert args[args.index("--parallel") + 1] == "2"
    assert "--sp" in args and "--norestart" in args and "--json" in args
    assert arguments["threads"] == ["2", "2", "2"]
    assert os.environ["OMP_NUM_THREADS"] == "97"
    assert "H" in arguments["geometry"]
    assert result.energy_ev == pytest.approx(-1.1000000123 * Hartree, abs=1e-10)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["xtb_version"] == "test-version"
    assert metadata["settings"]["charge"] == 1
    assert molecule.calc is None
    assert molecule.get_initial_charges().tolist() == [0.3, 0.7]


def test_xtb_anion_multiple_elements(tmp_path, water, fake_xtb):
    result = run_single_point(
        water, tmp_path / "run",
        config("xtb", fake_xtb, method="GFN2-xTB", basis="none", charge=-1, multiplicity=2),
    )
    args = json.loads((result.output_dir / "arguments.json").read_text())["args"]
    assert args[args.index("--chrg") + 1] == "-1"
    assert args[args.index("--uhf") + 1] == "1"
    recorded = read_geometry(result.output_dir / "geometry.xyz")
    assert recorded.get_chemical_symbols() == ["O", "H", "H"]
    assert recorded.positions == pytest.approx(water.positions)


@pytest.mark.parametrize("mode,message", [
    ("failure", "xTB failed"),
    ("missing-termination", "normal termination"),
    ("nan", "finite energy"),
    ("missing-json", "JSON results"),
    ("bad-json", "JSON results"),
    ("mismatch", "does not match"),
    ("json-nan", "does not match"),
    ("json-huge", "does not match"),
    ("wrong-method", "unexpected method"),
    ("missing-version", "did not report its version"),
    ("duplicate-energy", "one total energy"),
])
def test_xtb_failure_is_reported(tmp_path, molecule, fake_xtb, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_XTB_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, config("xtb", fake_xtb, method="GFN2-xTB", basis="none"))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "HF", "basis": "none"},
    {"method": "GFN2-xTB", "basis": "STO-3G"},
])
def test_xtb_invalid_settings_do_not_create_output(tmp_path, molecule, fake_xtb, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", config("xtb", fake_xtb, **overrides))
    assert not (tmp_path / "run").exists()


def test_xtb_cli(tmp_path, fake_xtb, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "xtb", "--executable", fake_xtb, "--method", "GFN2-xTB",
            "--basis", "none", "--charge", "0", "--multiplicity", "1"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("charge", [0, 1, -1])
def test_gfnff_single_point(tmp_path, water, fake_xtb, charge):
    water.positions[0, 0] = 0.123456789123456
    water.info["charge"] = 42
    original = water.copy()
    result = run_single_point(
        water, tmp_path / "run", config("xtb", fake_xtb, method="GFN-FF",
                                        basis="none", charge=charge, multiplicity=1),
    )
    args = json.loads((result.output_dir / "arguments.json").read_text())["args"]
    assert "--gfnff" in args and "--gfn" not in args and "--json" not in args
    assert args[args.index("--chrg") + 1] == str(charge)
    assert args[args.index("--uhf") + 1] == "0"
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(original.positions, abs=1e-15)
    assert result.energy_ev == pytest.approx(-1.1000000123 * Hartree, abs=1e-10)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["xtb_version"] == "6.7.1" and metadata["settings"]["method"] == "GFN-FF"
    assert water.info["charge"] == 42 and water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-termination", "normal termination"),
    ("wrong-method", "GFN-FF method"), ("nan", "finite energy"),
    ("duplicate-energy", "one total energy"), ("missing-summary", "one energy"),
    ("missing-charge", "one energy"), ("missing-version", "one energy"),
    ("mismatch", "energies differ"), ("summary-nan", "energies differ"),
    ("wrong-charge", "unexpected charge"), ("charge-nan", "unexpected charge"),
])
def test_gfnff_failures(tmp_path, water, fake_xtb, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_XTB_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(water, output, config("xtb", fake_xtb, method="GFN-FF", basis="none"))
    assert not (output / "metadata.json").exists()


def test_gfnff_validation_and_cli(tmp_path, water, fake_xtb, capsys):
    cfg = config("xtb", fake_xtb, method="GFN-FF", basis="none", multiplicity=2)
    with pytest.raises(ValueError, match="does not model spin"):
        run_single_point(water, tmp_path / "bad-spin", cfg)
    with pytest.raises(ValueError, match="H through Rn"):
        run_single_point(Atoms("Fr"), tmp_path / "bad-element",
                         config("xtb", fake_xtb, method="GFN-FF", basis="none"))
    xyz = tmp_path / "water.xyz"
    write(xyz, water)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "xtb", "--executable", fake_xtb, "--method", "GFN-FF",
                 "--basis", "none", "--charge", "1", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("charge", [0, 1])
def test_installed_gfnff_matches_direct_run(tmp_path, water, charge):
    program = os.environ.get("ASE_WORKFLOWS_XTB_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_XTB_EXECUTABLE to an xTB executable")
    result = run_single_point(
        water, tmp_path / "workflow",
        config("xtb", program, method="GFN-FF", basis="none", charge=charge, nprocs=1),
    )
    direct = tmp_path / "direct"
    direct.mkdir()
    write(direct / "water.xyz", water, format="xyz", fmt="% .17g")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run(
        [str(Path(program).resolve()), "water.xyz", "--sp", "--gfnff", "--chrg", str(charge),
         "--uhf", "0", "--parallel", "1", "--norestart"],
        cwd=direct, env=env, text=True, capture_output=True, check=True,
    )
    energy = re.findall(r"(?m)^\s*\|\s*TOTAL ENERGY\s+(\S+)\s+Eh\s*\|", process.stdout)
    assert len(energy) == 1
    assert result.energy_ev / Hartree == pytest.approx(float(energy[0]), abs=1e-9)
    assert not (result.output_dir / "xtbout.json").exists()


@pytest.mark.parametrize("method,charge,multiplicity,energy_hartree", [
    ("GFN0-xTB", 0, 1, -1.14997450),
    ("GFN2-xTB", 0, 1, -0.98198369),
    ("GFN1-xTB", 1, 2, -0.29081401),
])
def test_installed_xtb(tmp_path, method, charge, multiplicity, energy_hartree):
    program = os.environ.get("ASE_WORKFLOWS_XTB_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_XTB_EXECUTABLE to an xTB executable")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    result = run_single_point(
        atoms, tmp_path / "run",
        config("xtb", program, method=method, basis="none",
               charge=charge, multiplicity=multiplicity, nprocs=1),
    )
    assert result.energy_ev / Hartree == pytest.approx(energy_hartree, abs=1e-4)
    data = json.loads((result.output_dir / "xtbout.json").read_text())
    assert data["number of unpaired electrons"] == multiplicity - 1
    assert data["method"].lower() == method.lower()
    assert "normal termination of xtb" in (result.output_dir / "xtb.log").read_text()


def test_installed_xtb_water_anion_matches_direct_run(tmp_path, water):
    program = os.environ.get("ASE_WORKFLOWS_XTB_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_XTB_EXECUTABLE to an xTB executable")
    result = run_single_point(
        water, tmp_path / "workflow",
        config("xtb", program, method="GFN2-xTB", basis="none", charge=-1, multiplicity=2, nprocs=1),
    )
    direct = tmp_path / "direct"
    direct.mkdir()
    write(direct / "water.xyz", water)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run(
        [str(Path(program).resolve()), "water.xyz", "--sp", "--gfn", "2", "--chrg", "-1",
         "--uhf", "1", "--parallel", "1", "--norestart", "--json"],
        cwd=direct, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True,
    )
    reference = json.loads((direct / "xtbout.json").read_text())
    assert reference["number of unpaired electrons"] == 1
    assert result.energy_ev / Hartree == pytest.approx(reference["total energy"], abs=1e-6)


@pytest.fixture
def fake_psi4(tmp_path, monkeypatch):
    (tmp_path / "psi4.py").write_text(FAKE_PSI4)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def fake_pyscf(tmp_path, monkeypatch):
    (tmp_path / "pyscf.py").write_text(FAKE_PYSCF)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def fake_dftd4(tmp_path, monkeypatch):
    package = tmp_path / "dftd4"
    package.mkdir()
    (package / "__init__.py").write_text('__version__ = "test-dftd4"\n')
    (package / "ase.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes

class DFTD4(Calculator):
    implemented_properties = ["energy"]
    def __init__(self, method):
        super().__init__()
        self.method = method
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_DFTD4_FAILURE"):
            raise RuntimeError("simulated DFT-D4 failure")
        Path("dftd4-recorded.json").write_text(json.dumps({
            "method": self.method, "charge": atoms.get_initial_charges().sum(),
            "positions": atoms.positions.tolist(), "symbols": atoms.get_chemical_symbols(),
            "environment": [os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
        }))
        self.results["energy"] = float(os.environ.get("FAKE_DFTD4_ENERGY", "-0.125"))
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def fake_gpaw(tmp_path, monkeypatch):
    (tmp_path / "gpaw.py").write_text(FAKE_GPAW)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def fake_torchani(tmp_path, monkeypatch):
    (tmp_path / "torch.py").write_text("""\
import os
def set_num_threads(count):
    os.environ["FAKE_TORCH_THREADS"] = str(count)
""")
    (tmp_path / "torchani.py").write_text("""\
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ase.calculators.calculator import Calculator, all_changes

__version__ = "test-torchani"

class Tensor:
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return np.array([int(os.environ.get("FAKE_ANI_STATE", "1"))], dtype=np.float64)

def ANI2x(periodic_table_index):
    class Model:
        def to(self, device):
            self.device = device
            return self
        def double(self):
            self.dtype = "float64"
            return self
        def state_dict(self):
            return {"weights": Tensor()}
        def ase(self):
            model = self
            class FakeCalculator(Calculator):
                implemented_properties = ["energy"]
                def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                    super().calculate(atoms, properties, system_changes)
                    if os.environ.get("FAKE_ANI_FAILURE"):
                        raise RuntimeError("simulated TorchANI failure")
                    Path("torchani-recorded.json").write_text(json.dumps({
                        "periodic_table_index": periodic_table_index,
                        "device": model.device, "dtype": model.dtype,
                        "threads": os.environ["FAKE_TORCH_THREADS"],
                        "environment": [os.environ.get(name) for name in
                                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
                        "symbols": atoms.get_chemical_symbols(), "positions": atoms.positions.tolist(),
                    }))
                    self.results["energy"] = float(os.environ.get("FAKE_ANI_ENERGY", "-5.25"))
            return FakeCalculator()
    return Model()
models = SimpleNamespace(ANI2x=ANI2x)
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


def torchani_config(program, **overrides):
    values = dict(method="ANI-2x", basis="none")
    values.update(overrides)
    return config("torchani", program, **values)


@pytest.mark.parametrize("device", [None, "cpu", "cuda"])
def test_torchani_worker(tmp_path, water, fake_torchani, monkeypatch, device):
    water.positions += [2.123456789012345, -3, 4]
    water.set_initial_charges([0.3, -0.1, -0.2])
    water.set_initial_magnetic_moments([2, 1, 1])
    original = water.copy()
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(water, tmp_path / "run with spaces",
                              torchani_config(sys.executable, torchani_device=device))
    recorded = json.loads((result.output_dir / "torchani-recorded.json").read_text())
    assert recorded["periodic_table_index"] is True
    assert recorded["device"] == (device or "cpu") and recorded["dtype"] == "float64"
    assert recorded["threads"] == "2" and recorded["environment"] == ["2"] * 3
    assert os.environ["OMP_NUM_THREADS"] == "97"
    assert recorded["symbols"] == ["O", "H", "H"]
    assert recorded["positions"] == pytest.approx(original.positions, rel=0, abs=1e-15)
    assert result.energy_ev == pytest.approx(-5.25)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["torchani_version"] == "test-torchani"
    assert re.fullmatch(r"[0-9a-f]{64}", metadata["torchani_model_sha256"])
    assert water.positions == pytest.approx(original.positions)
    assert water.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert water.get_initial_magnetic_moments() == pytest.approx(original.get_initial_magnetic_moments())
    assert water.calc is None


def test_torchani_model_fingerprint(tmp_path, molecule, fake_torchani, monkeypatch):
    first = run_single_point(molecule, tmp_path / "first", torchani_config(sys.executable))
    monkeypatch.setenv("FAKE_ANI_STATE", "2")
    second = run_single_point(molecule, tmp_path / "second", torchani_config(sys.executable))
    assert json.loads(first.metadata.read_text())["torchani_model_sha256"] != \
        json.loads(second.metadata.read_text())["torchani_model_sha256"]


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_ANI_FAILURE", "1", "simulated TorchANI failure"),
    ("FAKE_ANI_ENERGY", "nan", "finite energy"),
])
def test_torchani_worker_failure(tmp_path, molecule, fake_torchani, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="TorchANI worker failed"):
        run_single_point(molecule, output, torchani_config(sys.executable))
    assert message in (output / "torchani-worker.log").read_text()
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "ANI-1x"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 3},
    {"torchani_device": "gpu"},
])
def test_torchani_invalid_settings(tmp_path, molecule, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", torchani_config(sys.executable, **overrides))
    assert not (tmp_path / "run").exists()


def test_torchani_invalid_inputs(tmp_path, molecule):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="supports only"):
        run_single_point(Atoms("P2"), output, torchani_config(sys.executable))
    molecule.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(molecule, output, torchani_config(sys.executable))
    with pytest.raises(ValueError, match="TorchANI-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, torchani_device="cpu"))
    assert not output.exists()


def test_torchani_cli(tmp_path, molecule, fake_torchani, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "torchani", "--executable", sys.executable,
                 "--method", "ANI2x", "--basis", "none", "--charge", "0",
                 "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]]),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]]),
])
def test_installed_torchani_matches_direct_calculation(tmp_path, symbols, positions):
    python = os.environ.get("ASE_WORKFLOWS_TORCHANI_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_TORCHANI_PYTHON to a Python with ASE and TorchANI")
    atoms = Atoms(symbols, positions=positions)
    result = run_single_point(atoms, tmp_path / "run with spaces", torchani_config(python, nprocs=1))
    direct = """
import json
from ase import Atoms
import torch
import torchani
torch.set_num_threads(1)
atoms = Atoms(SYMBOLS, positions=POSITIONS)
atoms.calc = torchani.models.ANI2x(periodic_table_index=True).to("cpu").double().ase()
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("SYMBOLS", repr(symbols)).replace("POSITIONS", repr(positions))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    reference = json.loads(process.stdout.splitlines()[-1])
    assert result.energy_ev == pytest.approx(reference["energy"], abs=1e-8)
    assert json.loads(result.metadata.read_text())["torchani_version"]


@pytest.fixture
def fake_mace(tmp_path, monkeypatch):
    package = tmp_path / "mace"
    package.mkdir()
    (package / "__init__.py").write_text('__version__ = "test-mace"\n')
    (package / "calculators.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes

def mace_off(model, device, default_dtype):
    class FakeCalculator(Calculator):
        implemented_properties = ["energy"]
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if os.environ.get("FAKE_MACE_FAILURE"):
                raise RuntimeError("simulated MACE failure")
            Path("mace-recorded.json").write_text(json.dumps({
                "model": str(model), "device": device, "dtype": default_dtype,
                "threads": os.environ["FAKE_TORCH_THREADS"],
                "environment": [os.environ.get(name) for name in
                                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
                "symbols": atoms.get_chemical_symbols(), "positions": atoms.positions.tolist(),
                "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(),
                "charges": atoms.get_initial_charges().tolist(),
                "magmoms": atoms.get_initial_magnetic_moments().tolist(),
            }))
            if os.environ.get("FAKE_MACE_MUTATE"):
                model.write_bytes(b"changed")
            self.results["energy"] = float(os.environ.get("FAKE_MACE_ENERGY", "-5.25"))
    return FakeCalculator()
mace_mp = mace_off
""")
    (tmp_path / "torch.py").write_text("""\
import os
def set_num_threads(count):
    os.environ["FAKE_TORCH_THREADS"] = str(count)
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def mace_checkpoint(tmp_path):
    path = tmp_path / "checkpoint [small].model"
    path.write_bytes(b"test model")
    return str(path)


def mace_config(program, checkpoint, **overrides):
    values = dict(method="MACE-OFF23", basis="none", mace_model_path=checkpoint)
    values.update(overrides)
    return config("mace_off", program, **values)


@pytest.mark.parametrize("device", [None, "cpu", "cuda"])
def test_mace_off_worker(tmp_path, water, fake_mace, mace_checkpoint, monkeypatch, device):
    water.positions += [2.123456789012345, -3, 4]
    water.set_initial_charges([0.3, -0.1, -0.2])
    water.set_initial_magnetic_moments([2, 1, 1])
    original = water.copy()
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(water, tmp_path / "run with spaces",
                              mace_config(sys.executable, mace_checkpoint, mace_device=device))
    recorded = json.loads((result.output_dir / "mace-recorded.json").read_text())
    assert recorded["model"] == mace_checkpoint
    assert recorded["device"] == (device or "cpu")
    assert recorded["dtype"] == "float64"
    assert recorded["threads"] == "2" and recorded["environment"] == ["2"] * 3
    assert os.environ["OMP_NUM_THREADS"] == "97"
    assert recorded["symbols"] == ["O", "H", "H"]
    assert recorded["positions"] == pytest.approx(original.positions, rel=0, abs=1e-15)
    assert result.energy_ev == pytest.approx(-5.25)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["mace_off_version"] == "test-mace"
    assert metadata["mace_model_sha256"] == hashlib.sha256(b"test model").hexdigest()
    assert water.positions == pytest.approx(original.positions)
    assert water.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert water.get_initial_magnetic_moments() == pytest.approx(original.get_initial_magnetic_moments())
    assert water.calc is None


def test_mace_off_relative_checkpoint(tmp_path, molecule, fake_mace, mace_checkpoint, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = Path(mace_checkpoint).name
    result = run_single_point(molecule, "run", mace_config(sys.executable, checkpoint))
    recorded = json.loads((result.output_dir / "mace-recorded.json").read_text())
    assert recorded["model"] == mace_checkpoint


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_MACE_FAILURE", "1", "simulated MACE failure"),
    ("FAKE_MACE_ENERGY", "nan", "finite energy"),
    ("FAKE_MACE_MUTATE", "1", "checkpoint changed"),
])
def test_mace_off_worker_failure(tmp_path, molecule, fake_mace, mace_checkpoint, monkeypatch,
                                 variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="MACE-OFF worker failed"):
        run_single_point(molecule, output, mace_config(sys.executable, mace_checkpoint))
    assert message in (output / "mace_off-worker.log").read_text()
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "MACE-MP"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 3},
    {"mace_model_path": None}, {"mace_model_path": "missing.model"}, {"mace_device": "gpu"},
])
def test_mace_off_invalid_settings(tmp_path, molecule, mace_checkpoint, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", mace_config(sys.executable, mace_checkpoint, **overrides))
    assert not (tmp_path / "run").exists()


def test_mace_off_invalid_inputs(tmp_path, molecule, mace_checkpoint):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="supports only"):
        run_single_point(Atoms("NaCl"), output, mace_config(sys.executable, mace_checkpoint))
    molecule.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(molecule, output, mace_config(sys.executable, mace_checkpoint))
    with pytest.raises(ValueError, match="MACE-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, mace_model_path=mace_checkpoint))
    empty = tmp_path / "empty.model"
    empty.touch()
    with pytest.raises(ValueError, match="nonempty"):
        run_single_point(Atoms("H2"), output, mace_config(sys.executable, str(empty)))
    assert not output.exists()


def test_mace_off_cli(tmp_path, molecule, fake_mace, mace_checkpoint, capsys):
    xyz = tmp_path / "h2.xyz"
    write(xyz, molecule)
    assert main(["--geometry", str(xyz), "--output", str(tmp_path / "run"),
                 "--engine", "mace_off", "--executable", sys.executable,
                 "--method", "MACE-OFF23", "--basis", "none", "--charge", "0",
                 "--multiplicity", "1", "--mace-model-path", mace_checkpoint]) == 0
    assert "Energy:" in capsys.readouterr().out


def test_installed_mace_off_matches_direct_calculation(tmp_path, water):
    python = os.environ.get("ASE_WORKFLOWS_MACE_PYTHON")
    checkpoint = os.environ.get("ASE_WORKFLOWS_MACE_OFF_MODEL")
    if not python or not checkpoint:
        pytest.skip("Set ASE_WORKFLOWS_MACE_PYTHON and ASE_WORKFLOWS_MACE_OFF_MODEL")
    result = run_single_point(water, tmp_path / "run with spaces",
                              mace_config(python, checkpoint, nprocs=1))
    direct = """
import json
from pathlib import Path
from ase import Atoms
from mace.calculators import mace_off
import torch
torch.set_num_threads(1)
atoms = Atoms("OH2", positions=[[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]])
atoms.calc = mace_off(model=Path(MODEL), device="cpu", default_dtype="float64")
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("MODEL", repr(str(Path(checkpoint).resolve())))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    reference = json.loads(process.stdout.splitlines()[-1])
    assert result.energy_ev == pytest.approx(reference["energy"], abs=1e-10)
    assert json.loads(result.metadata.read_text())["mace_off_version"]


def mace_mp_config(program, checkpoint, **overrides):
    values = dict(method="MACE-MP", basis="none", mace_model_path=checkpoint)
    values.update(overrides)
    return config("mace_mp", program, **values)


@pytest.mark.parametrize("pbc", [[True, True, True], [True, True, False], [False, False, False]])
def test_mace_mp_worker_preserves_structure(tmp_path, fake_mace, mace_checkpoint, pbc):
    atoms = Atoms("Na", positions=[[0.123456789012345, 0.4, 0.6]],
                  cell=[[3.123456789012345, 0.1, 0], [0, 3.5, 0.2], [0, 0, 4]],
                  pbc=pbc)
    atoms.set_initial_charges([0.3])
    atoms.set_initial_magnetic_moments([2])
    result = run_single_point(atoms, tmp_path / "run with spaces",
                              mace_mp_config(sys.executable, mace_checkpoint, mace_device="cuda"))
    recorded = json.loads((result.output_dir / "mace-recorded.json").read_text())
    assert recorded["model"] == mace_checkpoint
    assert recorded["device"] == "cuda" and recorded["dtype"] == "float64"
    assert recorded["threads"] == "2" and recorded["environment"] == ["2"] * 3
    assert recorded["positions"] == pytest.approx(atoms.positions, rel=0, abs=1e-15)
    assert recorded["cell"] == pytest.approx(atoms.cell.array, rel=0, abs=1e-15)
    assert recorded["pbc"] == pbc
    assert recorded["charges"] == [0] and recorded["magmoms"] == [0]
    assert atoms.get_initial_charges() == pytest.approx([0.3])
    assert atoms.get_initial_magnetic_moments() == pytest.approx([2])
    assert atoms.calc is None
    assert result.energy_ev == pytest.approx(-5.25)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["mace_mp_version"] == "test-mace"
    assert metadata["mace_model_sha256"] == hashlib.sha256(b"test model").hexdigest()


@pytest.mark.parametrize("overrides", [
    {"method": "MACE-OFF23"}, {"basis": "STO-3G"}, {"charge": 1},
    {"multiplicity": 3}, {"mace_model_path": None}, {"mace_device": "gpu"},
])
def test_mace_mp_invalid_settings(tmp_path, mace_checkpoint, overrides):
    with pytest.raises(ValueError):
        run_single_point(Atoms("Na"), tmp_path / "run",
                         mace_mp_config(sys.executable, mace_checkpoint, **overrides))
    assert not (tmp_path / "run").exists()


def test_mace_mp_invalid_cell(tmp_path, mace_checkpoint):
    atoms = Atoms("Na", cell=[[1, 0, 0], [2, 0, 0], [0, 0, 3]], pbc=True)
    with pytest.raises(ValueError, match="linearly independent"):
        run_single_point(atoms, tmp_path / "run", mace_mp_config(sys.executable, mace_checkpoint))
    atoms.cell[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        run_single_point(atoms, tmp_path / "run", mace_mp_config(sys.executable, mace_checkpoint))
    assert not (tmp_path / "run").exists()


def test_mace_mp_rejects_constraints(tmp_path, mace_checkpoint):
    from ase.constraints import FixAtoms

    atoms = Atoms("Na", cell=[3, 3, 3], pbc=True)
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, tmp_path / "run", mace_mp_config(sys.executable, mace_checkpoint))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_MACE_FAILURE", "1", "simulated MACE failure"),
    ("FAKE_MACE_ENERGY", "nan", "finite energy"),
    ("FAKE_MACE_MUTATE", "1", "checkpoint changed"),
])
def test_mace_mp_worker_failure(tmp_path, fake_mace, mace_checkpoint, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="MACE-MP worker failed"):
        run_single_point(Atoms("Na"), output, mace_mp_config(sys.executable, mace_checkpoint))
    assert message in (output / "mace_mp-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_mace_mp_cli(tmp_path, fake_mace, mace_checkpoint, capsys):
    structure = tmp_path / "sodium.extxyz"
    write(structure, Atoms("Na", cell=[3, 3, 3], pbc=True))
    assert main(["--geometry", str(structure), "--output", str(tmp_path / "run"),
                 "--engine", "mace_mp", "--executable", sys.executable,
                 "--method", "MACE-MP", "--basis", "none", "--charge", "0",
                 "--multiplicity", "1", "--mace-model-path", mace_checkpoint]) == 0
    assert "Energy:" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "mace-recorded.json").read_text())["pbc"] == [True] * 3


@pytest.mark.parametrize("pbc", [[True, True, True], [True, True, False]])
def test_installed_mace_mp_matches_direct_calculation(tmp_path, pbc):
    python = os.environ.get("ASE_WORKFLOWS_MACE_PYTHON")
    checkpoint = os.environ.get("ASE_WORKFLOWS_MACE_MP_MODEL")
    if not python or not checkpoint:
        pytest.skip("Set ASE_WORKFLOWS_MACE_PYTHON and ASE_WORKFLOWS_MACE_MP_MODEL")
    atoms = Atoms("Si2", positions=[[0, 0, 0], [1.3575, 1.3575, 1.3575]], cell=[5.43] * 3, pbc=pbc)
    result = run_single_point(atoms, tmp_path / "run", mace_mp_config(python, checkpoint, nprocs=1))
    direct = """
import json
from pathlib import Path
from ase import Atoms
from mace.calculators import mace_mp
import torch
torch.set_num_threads(1)
atoms = Atoms("Si2", positions=[[0, 0, 0], [1.3575, 1.3575, 1.3575]], cell=[5.43] * 3, pbc=PBC)
atoms.calc = mace_mp(model=Path(MODEL), device="cpu", default_dtype="float64")
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("MODEL", repr(str(Path(checkpoint).resolve()))).replace("PBC", repr(pbc))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-10)


@pytest.fixture
def fake_chgnet(tmp_path, monkeypatch):
    package = tmp_path / "chgnet"
    (package / "model").mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "test-chgnet"\n')
    (package / "model" / "__init__.py").write_text("")
    (package / "model" / "model.py").write_text("""\
import os
import numpy as np

class Tensor:
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return np.array([int(os.environ.get("FAKE_CHGNET_STATE", "1"))], dtype=np.float32)

class CHGNet:
    @classmethod
    def load(cls, model_name, use_device, verbose):
        model = cls()
        model.name, model.device, model.verbose = model_name, use_device, verbose
        model.version = os.environ.get("FAKE_CHGNET_VERSION", model_name)
        return model
    def state_dict(self): return {"weights": Tensor()}
""")
    (package / "model" / "dynamics.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes

class CHGNetCalculator(Calculator):
    implemented_properties = ["energy"]
    def __init__(self, model, use_device, on_isolated_atoms):
        super().__init__()
        self.model, self.device, self.isolated = model, use_device, on_isolated_atoms
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_CHGNET_FAILURE"):
            raise RuntimeError("simulated CHGNet failure")
        Path("chgnet-recorded.json").write_text(json.dumps({
            "model": self.model.name, "model_device": self.model.device,
            "verbose": self.model.verbose, "device": self.device, "isolated": self.isolated,
            "threads": os.environ["FAKE_TORCH_THREADS"],
            "environment": [os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
            "symbols": atoms.get_chemical_symbols(), "positions": atoms.positions.tolist(),
            "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(),
            "charges": atoms.get_initial_charges().tolist(),
            "magmoms": atoms.get_initial_magnetic_moments().tolist(),
        }))
        self.results["energy"] = float(os.environ.get("FAKE_CHGNET_ENERGY", "-5.25"))
""")
    (tmp_path / "torch.py").write_text("""\
import os
def set_num_threads(count):
    os.environ["FAKE_TORCH_THREADS"] = str(count)
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


def chgnet_config(program, **overrides):
    values = dict(method="CHGNet", basis="none")
    values.update(overrides)
    return config("chgnet", program, **values)


@pytest.mark.parametrize("device", [None, "cpu", "cuda"])
def test_chgnet_worker(tmp_path, fake_chgnet, monkeypatch, device):
    atoms = Atoms("Na", positions=[[0.123456789012345, 0.4, 0.6]],
                  cell=[[3.123456789012345, 0.1, 0], [0, 3.5, 0.2], [0, 0, 4]], pbc=True)
    atoms.set_initial_charges([0.3])
    atoms.set_initial_magnetic_moments([2])
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(atoms, tmp_path / "run with spaces",
                              chgnet_config(sys.executable, chgnet_device=device))
    recorded = json.loads((result.output_dir / "chgnet-recorded.json").read_text())
    assert recorded["model"] == "0.3.0" and recorded["verbose"] is False
    assert recorded["device"] == recorded["model_device"] == (device or "cpu")
    assert recorded["isolated"] == "error"
    assert recorded["threads"] == "2" and recorded["environment"] == ["2"] * 3
    assert os.environ["OMP_NUM_THREADS"] == "97"
    assert recorded["symbols"] == ["Na"] and recorded["pbc"] == [True] * 3
    assert recorded["positions"] == pytest.approx(atoms.positions, rel=0, abs=1e-15)
    assert recorded["cell"] == pytest.approx(atoms.cell.array, rel=0, abs=1e-15)
    assert recorded["charges"] == [0] and recorded["magmoms"] == [0]
    assert atoms.get_initial_charges() == pytest.approx([0.3])
    assert atoms.get_initial_magnetic_moments() == pytest.approx([2])
    assert atoms.calc is None and result.energy_ev == pytest.approx(-5.25)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["chgnet_version"] == "test-chgnet" and metadata["chgnet_model"] == "0.3.0"
    assert re.fullmatch(r"[0-9a-f]{64}", metadata["chgnet_model_sha256"])


def test_chgnet_fingerprint(tmp_path, fake_chgnet, monkeypatch):
    atoms = Atoms("Na", cell=[3, 3, 3], pbc=True)
    first = run_single_point(atoms, tmp_path / "first", chgnet_config(sys.executable))
    monkeypatch.setenv("FAKE_CHGNET_STATE", "2")
    second = run_single_point(atoms, tmp_path / "second", chgnet_config(sys.executable))
    assert json.loads(first.metadata.read_text())["chgnet_model_sha256"] != \
        json.loads(second.metadata.read_text())["chgnet_model_sha256"]


@pytest.mark.parametrize("overrides", [
    {"method": "MACE-MP"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 3},
    {"chgnet_device": "gpu"},
])
def test_chgnet_invalid_settings(tmp_path, overrides):
    atoms = Atoms("Na", cell=[3, 3, 3], pbc=True)
    with pytest.raises(ValueError):
        run_single_point(atoms, tmp_path / "run", chgnet_config(sys.executable, **overrides))
    assert not (tmp_path / "run").exists()


def test_chgnet_invalid_geometries(tmp_path):
    from ase.constraints import FixAtoms

    atoms = Atoms("Na", cell=[3, 3, 3], pbc=True)
    output = tmp_path / "run"
    atoms.pbc = [True, True, False]
    with pytest.raises(ValueError, match="fully periodic"):
        run_single_point(atoms, output, chgnet_config(sys.executable))
    atoms.pbc = False
    with pytest.raises(ValueError, match="fully periodic"):
        run_single_point(atoms, output, chgnet_config(sys.executable))
    atoms.pbc = True
    atoms.cell[2] = atoms.cell[1]
    with pytest.raises(ValueError, match="linearly independent"):
        run_single_point(atoms, output, chgnet_config(sys.executable))
    atoms.cell[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        run_single_point(atoms, output, chgnet_config(sys.executable))
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, chgnet_config(sys.executable))
    with pytest.raises(ValueError, match="CHGNet-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, chgnet_device="cpu"))
    assert not output.exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_CHGNET_FAILURE", "1", "simulated CHGNet failure"),
    ("FAKE_CHGNET_ENERGY", "nan", "finite energy"),
    ("FAKE_CHGNET_VERSION", "other", "Unexpected CHGNet model version"),
])
def test_chgnet_failure(tmp_path, fake_chgnet, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="CHGNet worker failed"):
        run_single_point(Atoms("Na", cell=[3, 3, 3], pbc=True), output, chgnet_config(sys.executable))
    assert message in (output / "chgnet-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_chgnet_cli(tmp_path, fake_chgnet, capsys):
    structure = tmp_path / "sodium.extxyz"
    write(structure, Atoms("Na", cell=[3, 3, 3], pbc=True))
    assert main(["--geometry", str(structure), "--output", str(tmp_path / "run"),
                 "--engine", "chgnet", "--executable", sys.executable, "--method", "CHGNet",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "chgnet-recorded.json").read_text())["pbc"] == [True] * 3


@pytest.mark.parametrize("symbols,positions", [
    ("Si2", [[0, 0, 0], [1.3575, 1.3575, 1.3575]]),
    ("LiFeO2", [[0, 0, 0], [2, 2, 2], [1, 1, 1], [3, 3, 3]]),
])
def test_installed_chgnet_matches_direct_calculation(tmp_path, symbols, positions):
    python = os.environ.get("ASE_WORKFLOWS_CHGNET_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_CHGNET_PYTHON to a Python with CHGNet and ASE")
    atoms = Atoms(symbols, positions=positions, cell=[5.43] * 3, pbc=True)
    result = run_single_point(atoms, tmp_path / "run", chgnet_config(python, nprocs=1))
    direct = """
import json
from ase import Atoms
from chgnet.model.model import CHGNet
from pymatgen.io.ase import AseAtomsAdaptor
import torch
torch.set_num_threads(1)
atoms = Atoms(SYMBOLS, positions=POSITIONS, cell=[5.43] * 3, pbc=True)
model = CHGNet.load(model_name="0.3.0")
prediction = model.predict_structure(AseAtomsAdaptor.get_structure(atoms), task="e")
print(json.dumps({"energy": float(prediction["e"]) * len(atoms)}))
""".replace("SYMBOLS", repr(symbols)).replace("POSITIONS", repr(positions))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CHGNET_DEVICE="cpu")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-6)


@pytest.fixture
def fake_deepmd(tmp_path, monkeypatch):
    package = tmp_path / "deepmd"
    package.mkdir()
    (package / "__init__.py").write_text(
        'import os\n__version__ = os.environ.get("FAKE_DEEPMD_VERSION", "3.2.1")\n'
    )
    (package / "calculator.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes
class Model:
    has_spin = bool(os.environ.get("FAKE_DEEPMD_SPIN"))
    has_efield = bool(os.environ.get("FAKE_DEEPMD_EFIELD"))
    def get_dim_fparam(self):
        return int(os.environ.get("FAKE_DEEPMD_FPARAM", "0"))
    def get_dim_aparam(self):
        return int(os.environ.get("FAKE_DEEPMD_APARAM", "0"))
    def has_chg_spin_ebd(self):
        return bool(os.environ.get("FAKE_DEEPMD_CHARGE_SPIN"))
    def get_ntypes_spin(self):
        return int(os.environ.get("FAKE_DEEPMD_LEGACY_SPIN", "0"))
    def get_type_map(self):
        return os.environ.get("FAKE_DEEPMD_TYPES", "Na,Cl").split(",")
    def get_ntypes(self):
        return 2
class DP(Calculator):
    implemented_properties = ["energy"]
    def __init__(self, model, head=None):
        super().__init__()
        self.path, self.head, self.dp = model, head, Model()
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_DEEPMD_FAILURE"):
            raise RuntimeError("simulated DeePMD failure")
        if os.environ.get("FAKE_DEEPMD_CHANGE_MODEL"):
            Path(self.path).write_text("changed")
        Path("deepmd-recorded.json").write_text(json.dumps({
            "path": self.path, "head": self.head, "symbols": atoms.get_chemical_symbols(),
            "positions": atoms.positions.tolist(), "cell": atoms.cell.array.tolist(),
            "pbc": atoms.pbc.tolist(), "info": atoms.info,
            "charges": atoms.get_initial_charges().tolist(), "tags": atoms.get_tags().tolist(),
            "environment": [os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                             "DP_INTRA_OP_PARALLELISM_THREADS", "DP_INTER_OP_PARALLELISM_THREADS")],
        }))
        self.results["energy"] = float(os.environ.get("FAKE_DEEPMD_ENERGY", "-5.25"))
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def deepmd_model(tmp_path):
    path = tmp_path / "deep model.pth"
    path.write_text("trusted model")
    return str(path)


def deepmd_config(program, model, **overrides):
    values = dict(method="DeePMD", basis="none", deepmd_model_path=model)
    values.update(overrides)
    return config("deepmd", program, **values)


@pytest.mark.parametrize("pbc", [False, True])
def test_deepmd_worker(tmp_path, fake_deepmd, deepmd_model, pbc):
    atoms = Atoms("NaCl", positions=[[0.125, 0.4, 0.6], [1.2, 1.4, 1.6]],
                  cell=[[3.125, 0.1, 0], [0, 3.5, 0.2], [0, 0, 4]], pbc=pbc)
    atoms.info["charge"] = 99
    atoms.set_initial_charges([0.3, -0.3])
    atoms.set_tags([2, 3])
    result = run_single_point(atoms, tmp_path / "run", deepmd_config(sys.executable, deepmd_model))
    recorded = json.loads((result.output_dir / "deepmd-recorded.json").read_text())
    assert recorded["path"] == deepmd_model and recorded["head"] is None
    assert recorded["symbols"] == ["Na", "Cl"] and recorded["pbc"] == atoms.pbc.tolist()
    assert recorded["positions"] == pytest.approx(atoms.positions, abs=1e-15)
    assert recorded["cell"] == pytest.approx(atoms.cell.array, abs=1e-15)
    assert recorded["info"] == {} and recorded["charges"] == [0, 0] and recorded["tags"] == [0, 0]
    assert recorded["environment"] == ["2", "2", "2", "2", "1"]
    assert atoms.info["charge"] == 99 and atoms.get_tags().tolist() == [2, 3] and atoms.calc is None
    assert result.energy_ev == pytest.approx(-5.25)
    metadata = json.loads(result.metadata.read_text())
    raw = json.loads((result.output_dir / "deepmd-result.json").read_text())
    assert raw["model_type_map"] == ["Na", "Cl"]
    assert metadata["deepmd_version"] == "3.2.1"
    assert metadata["deepmd_model_sha256"] == hashlib.sha256(Path(deepmd_model).read_bytes()).hexdigest()
    assert metadata["settings"]["deepmd_model_path"] == deepmd_model


@pytest.mark.parametrize("overrides", [
    {"method": "MACE"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 3},
    {"deepmd_model_path": "missing"},
])
def test_deepmd_invalid_settings(tmp_path, deepmd_model, overrides):
    with pytest.raises(ValueError):
        run_single_point(Atoms("Na", cell=[3, 3, 3], pbc=True), tmp_path / "run",
                         deepmd_config(sys.executable, deepmd_model, **overrides))
    assert not (tmp_path / "run").exists()


def test_deepmd_invalid_geometry_and_other_engine(tmp_path, deepmd_model):
    output = tmp_path / "run"
    atoms = Atoms("Na", cell=[3, 3, 3], pbc=[True, True, False])
    with pytest.raises(ValueError, match="fully periodic or nonperiodic"):
        run_single_point(atoms, output, deepmd_config(sys.executable, deepmd_model))
    atoms.pbc = True
    atoms.cell = [0, 0, 0]
    with pytest.raises(ValueError, match="full-rank"):
        run_single_point(atoms, output, deepmd_config(sys.executable, deepmd_model))
    atoms.pbc = False
    atoms.cell[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        run_single_point(atoms, output, deepmd_config(sys.executable, deepmd_model))
    atoms.cell = [5, 5, 5]
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, deepmd_config(sys.executable, deepmd_model))
    with pytest.raises(ValueError, match="DeePMD-kit-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, deepmd_model_path=deepmd_model))
    unsupported = tmp_path / "model.json"
    unsupported.write_text("{}")
    with pytest.raises(ValueError, match="single-file"):
        run_single_point(Atoms("Na"), output, deepmd_config(sys.executable, str(unsupported)))
    Path(deepmd_model).write_text("")
    with pytest.raises(ValueError, match="nonempty"):
        run_single_point(Atoms("Na"), output, deepmd_config(sys.executable, deepmd_model))
    assert not output.exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_DEEPMD_FAILURE", "1", "simulated DeePMD failure"),
    ("FAKE_DEEPMD_ENERGY", "nan", "finite energy"),
    ("FAKE_DEEPMD_CHANGE_MODEL", "1", "model changed"),
    ("FAKE_DEEPMD_VERSION", "3.1.0", "3.2.1"),
    ("FAKE_DEEPMD_VERSION", "3.3.0", "3.2.1"),
    ("FAKE_DEEPMD_FPARAM", "1", "additional state inputs"),
    ("FAKE_DEEPMD_APARAM", "1", "additional state inputs"),
    ("FAKE_DEEPMD_SPIN", "1", "additional state inputs"),
    ("FAKE_DEEPMD_LEGACY_SPIN", "1", "additional state inputs"),
    ("FAKE_DEEPMD_CHARGE_SPIN", "1", "additional state inputs"),
    ("FAKE_DEEPMD_EFIELD", "1", "additional state inputs"),
    ("FAKE_DEEPMD_TYPES", "Na,Na", "type map"),
    ("FAKE_DEEPMD_TYPES", "H,O", "type map"),
])
def test_deepmd_failure(tmp_path, fake_deepmd, deepmd_model, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="DeePMD-kit worker failed"):
        run_single_point(Atoms("Na"), output, deepmd_config(sys.executable, deepmd_model))
    assert message in (output / "deepmd-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_deepmd_cli(tmp_path, fake_deepmd, deepmd_model, capsys):
    structure = tmp_path / "sodium.extxyz"
    write(structure, Atoms("Na", cell=[3, 3, 3], pbc=True))
    assert main(["--geometry", str(structure), "--output", str(tmp_path / "run"),
                 "--engine", "deepmd", "--executable", sys.executable, "--method", "DeePMD",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1",
                 "--deepmd-model-path", deepmd_model]) == 0
    assert "Energy:" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "deepmd-recorded.json").read_text())["pbc"] == [True] * 3


@pytest.mark.parametrize("pbc", [True, False])
def test_installed_deepmd_matches_direct_calculation(tmp_path, pbc):
    python = os.environ.get("ASE_WORKFLOWS_DEEPMD_PYTHON")
    model = os.environ.get("ASE_WORKFLOWS_DEEPMD_MODEL")
    if not python or not model:
        pytest.skip("Set ASE_WORKFLOWS_DEEPMD_PYTHON and ASE_WORKFLOWS_DEEPMD_MODEL")
    atoms = Atoms("H2O", positions=[[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0]],
                  cell=[10] * 3, pbc=pbc)
    result = run_single_point(atoms, tmp_path / "run", deepmd_config(python, model, nprocs=1))
    direct = """
import json
from ase import Atoms
from deepmd.calculator import DP
atoms = Atoms("H2O", positions=[[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0]],
              cell=[10] * 3, pbc=PBC)
atoms.calc = DP(model=MODEL)
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("PBC", repr(pbc)).replace("MODEL", repr(str(Path(model).resolve())))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               DP_INTRA_OP_PARALLELISM_THREADS="1", DP_INTER_OP_PARALLELISM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-6)


@pytest.fixture
def fake_nequip(tmp_path, monkeypatch):
    package = tmp_path / "nequip"
    (package / "integrations").mkdir(parents=True)
    (package / "__init__.py").write_text(
        'import os\n__version__ = os.environ.get("FAKE_NEQUIP_VERSION", "0.19.3")\n'
    )
    (package / "integrations" / "__init__.py").write_text("")
    (package / "integrations" / "ase.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes
class NequIPCalculator(Calculator):
    implemented_properties = ["energy"]
    @classmethod
    def from_compiled_model(cls, **kwargs):
        calc = cls()
        calc.options = kwargs
        return calc
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_NEQUIP_FAILURE"):
            raise RuntimeError("simulated NequIP failure")
        if os.environ.get("FAKE_NEQUIP_CHANGE_MODEL"):
            Path(self.options["compile_path"]).write_text("changed")
        Path("nequip-recorded.json").write_text(json.dumps({
            "options": self.options, "positions": atoms.positions.tolist(),
            "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(),
            "info": atoms.info, "charges": atoms.get_initial_charges().tolist(),
            "tags": atoms.get_tags().tolist(), "threads": os.environ["FAKE_TORCH_THREADS"],
            "environment": [os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
        }))
        self.results["energy"] = float(os.environ.get("FAKE_NEQUIP_ENERGY", "-5.25")) * self.options["energy_units_to_eV"]
""")
    (tmp_path / "torch.py").write_text("""\
import os
def set_num_threads(count):
    os.environ["FAKE_TORCH_THREADS"] = str(count)
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def nequip_model(tmp_path):
    path = tmp_path / "compiled model.nequip.pt2"
    path.write_text("trusted model")
    return str(path)


def nequip_config(program, model, **overrides):
    values = dict(method="NequIP", basis="none", nequip_model_path=model,
                  nequip_energy_units_to_ev=2.0, nequip_length_units_to_angstrom=0.5)
    values.update(overrides)
    return config("nequip", program, **values)


@pytest.mark.parametrize("pbc,device,mapping", [
    (False, None, None),
    (True, "cpu", {"Na": "sodium", "Cl": "chlorine"}),
    ([True, True, False], "cuda", None),
])
def test_nequip_worker(tmp_path, fake_nequip, nequip_model, pbc, device, mapping):
    atoms = Atoms("NaCl", positions=[[0.125, 0.4, 0.6], [1.2, 1.4, 1.6]],
                  cell=[[3.125, 0.1, 0], [0, 3.5, 0.2], [0, 0, 4]], pbc=pbc)
    atoms.info["charge"] = 99
    atoms.set_initial_charges([0.3, -0.3])
    atoms.set_tags([2, 3])
    result = run_single_point(atoms, tmp_path / "run", nequip_config(
        sys.executable, nequip_model, nequip_device=device, nequip_species_map=mapping))
    recorded = json.loads((result.output_dir / "nequip-recorded.json").read_text())
    assert recorded["options"] == {
        "compile_path": nequip_model, "device": device or "cpu",
        "chemical_species_to_atom_type_map": mapping or True,
        "energy_units_to_eV": 2.0, "length_units_to_A": 0.5,
    }
    assert recorded["positions"] == pytest.approx(atoms.positions / 0.5, abs=1e-15)
    assert recorded["cell"] == pytest.approx(atoms.cell.array / 0.5, abs=1e-15)
    assert recorded["pbc"] == atoms.pbc.tolist()
    assert recorded["info"] == {} and recorded["charges"] == [0, 0] and recorded["tags"] == [0, 0]
    assert recorded["threads"] == "2" and recorded["environment"] == ["2"] * 3
    assert atoms.info["charge"] == 99 and atoms.get_tags().tolist() == [2, 3] and atoms.calc is None
    assert result.energy_ev == pytest.approx(-10.5)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["nequip_version"] == "0.19.3"
    assert metadata["nequip_model_sha256"] == hashlib.sha256(Path(nequip_model).read_bytes()).hexdigest()
    assert metadata["settings"]["nequip_species_map"] == mapping


@pytest.mark.parametrize("overrides", [
    {"method": "MACE"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 3},
    {"nequip_device": "gpu"}, {"nequip_model_path": "missing"},
    {"nequip_energy_units_to_ev": None}, {"nequip_energy_units_to_ev": -1},
    {"nequip_energy_units_to_ev": True}, {"nequip_energy_units_to_ev": float("inf")},
    {"nequip_length_units_to_angstrom": None}, {"nequip_length_units_to_angstrom": 0},
    {"nequip_length_units_to_angstrom": float("nan")},
    {"nequip_species_map": {}}, {"nequip_species_map": {"Na": ""}},
    {"nequip_species_map": {"Na": "Na", "Cl": "Cl"}},
])
def test_nequip_invalid_settings(tmp_path, nequip_model, overrides):
    with pytest.raises(ValueError):
        run_single_point(Atoms("Na", cell=[3, 3, 3], pbc=True), tmp_path / "run",
                         nequip_config(sys.executable, nequip_model, **overrides))
    assert not (tmp_path / "run").exists()


def test_nequip_invalid_geometry_and_other_engine(tmp_path, nequip_model):
    output = tmp_path / "run"
    atoms = Atoms("Na", pbc=True)
    with pytest.raises(ValueError, match="full-rank"):
        run_single_point(atoms, output, nequip_config(sys.executable, nequip_model))
    atoms.pbc = False
    atoms.cell[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        run_single_point(atoms, output, nequip_config(sys.executable, nequip_model))
    atoms.cell = [5, 5, 5]
    atoms.positions[0, 0] = 1
    with pytest.raises(ValueError, match="precision"):
        run_single_point(atoms, output, nequip_config(
            sys.executable, nequip_model, nequip_length_units_to_angstrom=1e-320))
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, nequip_config(sys.executable, nequip_model))
    with pytest.raises(ValueError, match="NequIP-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, nequip_device="cpu"))
    Path(nequip_model).write_text("")
    with pytest.raises(ValueError, match="nonempty"):
        run_single_point(Atoms("Na"), output, nequip_config(sys.executable, nequip_model))
    assert not output.exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_NEQUIP_FAILURE", "1", "simulated NequIP failure"),
    ("FAKE_NEQUIP_ENERGY", "nan", "finite energy"),
    ("FAKE_NEQUIP_CHANGE_MODEL", "1", "model changed"),
    ("FAKE_NEQUIP_VERSION", "0.18.0", "0.19.3"),
    ("FAKE_NEQUIP_VERSION", "0.20.0", "0.19.3"),
])
def test_nequip_failure(tmp_path, fake_nequip, nequip_model, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="NequIP worker failed"):
        run_single_point(Atoms("Na"), output, nequip_config(sys.executable, nequip_model))
    assert message in (output / "nequip-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_nequip_cli(tmp_path, fake_nequip, nequip_model, capsys):
    structure = tmp_path / "sodium.extxyz"
    write(structure, Atoms("Na", cell=[3, 3, 3], pbc=True))
    args = ["--geometry", str(structure), "--output", str(tmp_path / "run"),
            "--engine", "nequip", "--executable", sys.executable, "--method", "NequIP",
            "--basis", "none", "--charge", "0", "--multiplicity", "1",
            "--nequip-model-path", nequip_model, "--nequip-energy-units-to-ev", "2",
            "--nequip-length-units-to-angstrom", "0.5", "--nequip-species-map", "Na", "sodium"]
    assert main(args + ["--nequip-species-map", "Na", "sodium"]) == 1
    assert "only once" in capsys.readouterr().err
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "nequip-recorded.json").read_text())["options"][
        "chemical_species_to_atom_type_map"] == {"Na": "sodium"}


@pytest.mark.parametrize("pbc", [True, [True, True, False], False])
def test_installed_nequip_matches_direct_calculation(tmp_path, pbc):
    python = os.environ.get("ASE_WORKFLOWS_NEQUIP_PYTHON")
    model = os.environ.get("ASE_WORKFLOWS_NEQUIP_MODEL")
    if not python or not model:
        pytest.skip("Set ASE_WORKFLOWS_NEQUIP_PYTHON and ASE_WORKFLOWS_NEQUIP_MODEL")
    atoms = Atoms("Si2", positions=[[0, 0, 0], [1.3575, 1.3575, 1.3575]],
                  cell=[5.43] * 3, pbc=pbc)
    result = run_single_point(atoms, tmp_path / "run", nequip_config(python, model, nprocs=1))
    direct = """
import json
from ase import Atoms
from nequip.integrations.ase import NequIPCalculator
import torch
torch.set_num_threads(1)
atoms = Atoms("Si2", positions=[[0, 0, 0], [2.715, 2.715, 2.715]],
              cell=[10.86] * 3, pbc=PBC)
atoms.calc = NequIPCalculator.from_compiled_model(
    compile_path=MODEL, device="cpu", chemical_species_to_atom_type_map=True,
    energy_units_to_eV=2, length_units_to_A=0.5)
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("PBC", repr(pbc)).replace("MODEL", repr(str(Path(model).resolve())))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-6)


@pytest.fixture
def fake_matgl(tmp_path, monkeypatch):
    package = tmp_path / "matgl"
    (package / "apps").mkdir(parents=True)
    (package / "ext").mkdir()
    (package / "apps" / "__init__.py").write_text("")
    (package / "ext" / "__init__.py").write_text("")
    (package / "models.py").write_text("class M3GNet: pass\n")
    (package / "apps" / "pes.py").write_text("""\
from matgl.models import M3GNet
class Potential:
    def __init__(self, path):
        self.path = path
        self.model = M3GNet()
    def to(self, device):
        self.device = device
        return self
    def eval(self):
        self.evaluating = True
        return self
""")
    (package / "__init__.py").write_text("""\
import os
from matgl.apps.pes import Potential
__version__ = os.environ.get("FAKE_MATGL_VERSION", "4.2.0")
def load_model(path):
    if os.environ.get("FAKE_MATGL_WRONG_MODEL"):
        return object()
    return Potential(path)
""")
    (package / "ext" / "ase.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes
class PESCalculator(Calculator):
    implemented_properties = ["energy"]
    def __init__(self, potential, stress_unit):
        super().__init__()
        self.potential, self.stress_unit = potential, stress_unit
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_MATGL_FAILURE"):
            raise RuntimeError("simulated MatGL failure")
        if os.environ.get("FAKE_MATGL_CHANGE_MODEL"):
            (Path(self.potential.path) / "state.pt").write_text("changed")
        Path("matgl-recorded.json").write_text(json.dumps({
            "path": self.potential.path, "device": self.potential.device,
            "evaluating": self.potential.evaluating, "stress_unit": self.stress_unit,
            "symbols": atoms.get_chemical_symbols(), "positions": atoms.positions.tolist(),
            "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(), "info": atoms.info,
            "charges": atoms.get_initial_charges().tolist(), "tags": atoms.get_tags().tolist(),
            "threads": os.environ["FAKE_TORCH_THREADS"],
            "environment": [os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
        }))
        self.results["energy"] = float(os.environ.get("FAKE_MATGL_ENERGY", "-5.25"))
""")
    (tmp_path / "torch.py").write_text("""\
import os
def set_num_threads(count):
    os.environ["FAKE_TORCH_THREADS"] = str(count)
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def matgl_model(tmp_path):
    directory = tmp_path / "model with spaces"
    directory.mkdir()
    for name in ("model.json", "model.pt", "state.pt"):
        (directory / name).write_text(name)
    return str(directory)


def matgl_config(program, model, **overrides):
    values = dict(method="M3GNet", basis="none", matgl_model_dir=model)
    values.update(overrides)
    return config("matgl", program, **values)


@pytest.mark.parametrize("pbc,device", [
    (False, None), (True, "cpu"), ([True, True, False], "cuda"),
])
def test_matgl_worker(tmp_path, fake_matgl, matgl_model, pbc, device):
    atoms = Atoms("Na", positions=[[0.123456789012345, 0.4, 0.6]],
                  cell=[[3.123456789012345, 0.1, 0], [0, 3.5, 0.2], [0, 0, 4]], pbc=pbc)
    atoms.info["charge"] = 99
    atoms.set_initial_charges([0.3])
    atoms.set_tags([2])
    result = run_single_point(atoms, tmp_path / "run", matgl_config(
        sys.executable, matgl_model, matgl_device=device))
    recorded = json.loads((result.output_dir / "matgl-recorded.json").read_text())
    assert recorded["path"] == matgl_model and recorded["device"] == (device or "cpu")
    assert recorded["evaluating"] is True and recorded["stress_unit"] == "eV/A3"
    assert recorded["symbols"] == ["Na"] and recorded["pbc"] == atoms.pbc.tolist()
    assert recorded["positions"] == pytest.approx(atoms.positions, abs=1e-15)
    assert recorded["cell"] == pytest.approx(atoms.cell.array, abs=1e-15)
    assert recorded["info"] == {} and recorded["charges"] == [0] and recorded["tags"] == [0]
    assert recorded["threads"] == "2" and recorded["environment"] == ["2"] * 3
    assert atoms.info["charge"] == 99 and atoms.get_tags().tolist() == [2] and atoms.calc is None
    assert result.energy_ev == pytest.approx(-5.25)
    metadata = json.loads(result.metadata.read_text())
    raw = json.loads((result.output_dir / "matgl-result.json").read_text())
    assert metadata["matgl_version"] == "4.2.0"
    assert raw["model_files_sha256"] == {
        name: hashlib.sha256((Path(matgl_model) / name).read_bytes()).hexdigest()
        for name in ("model.json", "model.pt", "state.pt")
    }
    fingerprint = hashlib.sha256(json.dumps(
        raw["model_files_sha256"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert metadata["matgl_model_sha256"] == fingerprint


@pytest.mark.parametrize("overrides", [
    {"method": "MACE-MP"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 3},
    {"matgl_device": "gpu"}, {"matgl_model_dir": "missing"},
])
def test_matgl_invalid_settings(tmp_path, matgl_model, overrides):
    with pytest.raises(ValueError):
        run_single_point(Atoms("Na", cell=[3, 3, 3], pbc=True), tmp_path / "run",
                         matgl_config(sys.executable, matgl_model, **overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("name", ["model.json", "model.pt", "state.pt"])
def test_matgl_missing_or_empty_model_file(tmp_path, matgl_model, name):
    path = Path(matgl_model) / name
    path.unlink()
    for empty in (False, True):
        if empty:
            path.touch()
        with pytest.raises(ValueError, match=name):
            run_single_point(Atoms("Na"), tmp_path / "run", matgl_config(sys.executable, matgl_model))
    assert not (tmp_path / "run").exists()


def test_matgl_invalid_geometry_and_other_engine(tmp_path, matgl_model):
    output = tmp_path / "run"
    atoms = Atoms("Na", pbc=True)
    with pytest.raises(ValueError, match="full-rank"):
        run_single_point(atoms, output, matgl_config(sys.executable, matgl_model))
    atoms.pbc = False
    atoms.cell[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        run_single_point(atoms, output, matgl_config(sys.executable, matgl_model))
    atoms.cell = [5, 5, 5]
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, matgl_config(sys.executable, matgl_model))
    with pytest.raises(ValueError, match="MatGL-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, matgl_device="cpu"))
    assert not output.exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_MATGL_FAILURE", "1", "simulated MatGL failure"),
    ("FAKE_MATGL_ENERGY", "nan", "finite energy"),
    ("FAKE_MATGL_CHANGE_MODEL", "1", "model files changed"),
    ("FAKE_MATGL_WRONG_MODEL", "1", "M3GNet model"),
    ("FAKE_MATGL_VERSION", "3.0", "4.1 or later"),
])
def test_matgl_failure(tmp_path, fake_matgl, matgl_model, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="MatGL worker failed"):
        run_single_point(Atoms("Na"), output, matgl_config(sys.executable, matgl_model))
    assert message in (output / "matgl-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_matgl_cli(tmp_path, fake_matgl, matgl_model, capsys):
    structure = tmp_path / "sodium.extxyz"
    write(structure, Atoms("Na", cell=[3, 3, 3], pbc=True))
    assert main(["--geometry", str(structure), "--output", str(tmp_path / "run"),
                 "--engine", "matgl", "--executable", sys.executable, "--method", "M3GNet",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1",
                 "--matgl-model-dir", matgl_model]) == 0
    assert "Energy:" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "matgl-recorded.json").read_text())["pbc"] == [True] * 3


@pytest.mark.parametrize("symbols,positions,cell,pbc", [
    ("Si2", [[0, 0, 0], [1.3575, 1.3575, 1.3575]], [5.43] * 3, True),
    ("Li2O", [[0, 0, 0], [2, 2, 2], [1, 1, 1]], [5] * 3, [True, True, False]),
    ("H2O", [[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0]], [0] * 3, False),
])
def test_installed_matgl_matches_direct_calculation(tmp_path, symbols, positions, cell, pbc):
    python = os.environ.get("ASE_WORKFLOWS_MATGL_PYTHON")
    model = os.environ.get("ASE_WORKFLOWS_MATGL_MODEL")
    if not python or not model:
        pytest.skip("Set ASE_WORKFLOWS_MATGL_PYTHON and ASE_WORKFLOWS_MATGL_MODEL")
    atoms = Atoms(symbols, positions=positions, cell=cell, pbc=pbc)
    result = run_single_point(atoms, tmp_path / "run", matgl_config(python, model, nprocs=1))
    direct = """
import json
from ase import Atoms
import matgl
from matgl.ext.ase import PESCalculator
import torch
torch.set_num_threads(1)
atoms = Atoms(SYMBOLS, positions=POSITIONS, cell=CELL, pbc=PBC)
potential = matgl.load_model(MODEL).to("cpu").eval()
atoms.calc = PESCalculator(potential, stress_unit="eV/A3")
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("SYMBOLS", repr(symbols)).replace("POSITIONS", repr(positions)).replace(
        "CELL", repr(cell)).replace("PBC", repr(pbc)).replace("MODEL", repr(str(Path(model).resolve())))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-6)


@pytest.fixture
def fake_uma(tmp_path, monkeypatch):
    package = tmp_path / "fairchem" / "core"
    (package / "units" / "mlip_unit").mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "units" / "__init__.py").write_text("")
    (package / "units" / "mlip_unit" / "__init__.py").write_text("""\
def load_predict_unit(path, device, inference_settings):
    return {"path": str(path), "device": device, "inference_settings": inference_settings}
""")
    (package / "__init__.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes

class FAIRChemCalculator(Calculator):
    implemented_properties = ["energy"]
    def __init__(self, predictor, task_name):
        super().__init__()
        self.predictor, self.task_name = predictor, task_name
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_UMA_FAILURE"):
            raise RuntimeError("simulated UMA failure")
        if os.environ.get("FAKE_UMA_CHANGE_MODEL"):
            Path(self.predictor["path"]).write_text("changed")
        Path("uma-recorded.json").write_text(json.dumps({
            "predictor": self.predictor, "task": self.task_name, "info": atoms.info,
            "symbols": atoms.get_chemical_symbols(), "positions": atoms.positions.tolist(),
            "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(),
            "charges": atoms.get_initial_charges().tolist(),
            "threads": os.environ["FAKE_TORCH_THREADS"],
            "environment": [os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
        }))
        self.results["energy"] = float(os.environ.get("FAKE_UMA_ENERGY", "-5.25"))
""")
    dist = tmp_path / "fairchem_core-2.27.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: fairchem-core\nVersion: 2.27.0\n")
    (tmp_path / "torch.py").write_text("""\
import os
def set_num_threads(count):
    os.environ["FAKE_TORCH_THREADS"] = str(count)
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def uma_model(tmp_path):
    model = tmp_path / "uma checkpoint.pt"
    model.write_bytes(b"test model")
    return str(model)


def uma_config(program, model, **overrides):
    values = dict(method="UMA", basis="none", uma_model_path=model, uma_task="omol")
    values.update(overrides)
    return config("uma", program, **values)


@pytest.mark.parametrize("task,device", [("omol", None), ("omat", "cuda"), ("oc20", "cpu")])
def test_uma_worker(tmp_path, fake_uma, uma_model, task, device):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74123456789]],
                  cell=[5, 6, 7], pbc=[True, True, False])
    atoms.info.update(charge=99, spin=99, ignored="value")
    atoms.set_initial_charges([0.3, -0.3])
    result = run_single_point(atoms, tmp_path / "run", uma_config(
        sys.executable, uma_model, uma_task=task, uma_device=device,
        charge=1 if task == "omol" else 0, multiplicity=2 if task == "omol" else 1))
    recorded = json.loads((result.output_dir / "uma-recorded.json").read_text())
    assert recorded["predictor"] == {"path": uma_model, "device": device or "cpu",
                                      "inference_settings": "single_point"}
    assert recorded["task"] == task
    assert recorded["info"] == ({"charge": 1, "spin": 2} if task == "omol" else {})
    assert recorded["pbc"] == [True, True, False]
    assert recorded["positions"] == pytest.approx(atoms.positions, abs=1e-14)
    assert recorded["cell"] == pytest.approx(atoms.cell.array)
    assert recorded["charges"] == [0, 0]
    assert recorded["threads"] == "2" and recorded["environment"] == ["2"] * 3
    assert atoms.info["charge"] == 99 and atoms.calc is None
    assert result.energy_ev == pytest.approx(-5.25)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["uma_version"] == "2.27.0"
    assert metadata["uma_model_sha256"] == hashlib.sha256(Path(uma_model).read_bytes()).hexdigest()


@pytest.mark.parametrize("overrides", [
    {"method": "MACE"}, {"basis": "STO-3G"}, {"uma_task": None}, {"uma_task": "other"},
    {"uma_device": "gpu"}, {"uma_model_path": "missing"}, {"charge": 101},
    {"multiplicity": 101}, {"charge": 1, "multiplicity": 1},
    {"uma_task": "omat", "charge": 1}, {"uma_task": "omat", "multiplicity": 3},
])
def test_uma_invalid_settings(tmp_path, uma_model, overrides):
    with pytest.raises(ValueError):
        run_single_point(Atoms("H2"), tmp_path / "run", uma_config(sys.executable, uma_model, **overrides))
    assert not (tmp_path / "run").exists()


def test_uma_invalid_geometry_and_other_engine(tmp_path, uma_model):
    output = tmp_path / "run"
    atoms = Atoms("H2", pbc=True)
    with pytest.raises(ValueError, match="full-rank"):
        run_single_point(atoms, output, uma_config(sys.executable, uma_model))
    atoms.pbc = False
    atoms.cell[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        run_single_point(atoms, output, uma_config(sys.executable, uma_model))
    atoms.cell = [5, 5, 5]
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, uma_config(sys.executable, uma_model))
    with pytest.raises(ValueError, match="UMA-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, uma_task="omol"))
    assert not output.exists()


@pytest.mark.parametrize("variable,message", [
    ("FAKE_UMA_FAILURE", "simulated UMA failure"),
    ("FAKE_UMA_ENERGY", "finite energy"),
    ("FAKE_UMA_CHANGE_MODEL", "checkpoint changed"),
])
def test_uma_worker_failure(tmp_path, fake_uma, uma_model, monkeypatch, variable, message):
    monkeypatch.setenv(variable, "nan" if variable == "FAKE_UMA_ENERGY" else "1")
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="UMA worker failed"):
        run_single_point(Atoms("H2"), output, uma_config(sys.executable, uma_model))
    assert message in (output / "uma-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_uma_cli(tmp_path, fake_uma, uma_model, capsys):
    geometry = tmp_path / "water.xyz"
    write(geometry, Atoms("H2"))
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "uma", "--executable", sys.executable, "--method", "UMA",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1",
                 "--uma-model-path", uma_model, "--uma-task", "omol"]) == 0
    assert "Energy:" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "uma-recorded.json").read_text())["info"] == {"charge": 0, "spin": 1}


def test_esen_cli(tmp_path, fake_uma, uma_model, capsys):
    geometry = tmp_path / "water.xyz"
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    write(geometry, atoms)
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "uma", "--executable", sys.executable, "--method", "eSEN",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1",
                 "--uma-model-path", uma_model, "--uma-task", "omol"]) == 0
    recorded = json.loads((tmp_path / "run" / "uma-recorded.json").read_text())
    assert recorded["predictor"]["path"] == uma_model
    assert recorded["task"] == "omol" and recorded["info"] == {"charge": 0, "spin": 1}
    metadata = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert metadata["settings"]["method"] == "eSEN"
    assert metadata["uma_model_sha256"] == hashlib.sha256(Path(uma_model).read_bytes()).hexdigest()
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("overrides", [
    {"uma_task": "omat"}, {"charge": 1, "multiplicity": 2}, {"multiplicity": 3},
])
def test_esen_invalid_settings(tmp_path, uma_model, overrides):
    with pytest.raises(ValueError, match="eSEN"):
        run_single_point(Atoms("H2"), tmp_path / "run",
                         uma_config(sys.executable, uma_model, method="eSEN", **overrides))
    assert not (tmp_path / "run").exists()


def test_esen_rejects_periodic_geometry(tmp_path, uma_model):
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(Atoms("H2", cell=[5, 5, 5], pbc=True), tmp_path / "run",
                         uma_config(sys.executable, uma_model, method="eSEN"))
    assert not (tmp_path / "run").exists()


def test_installed_esen_matches_direct_calculation(tmp_path):
    python = os.environ.get("ASE_WORKFLOWS_ESEN_PYTHON")
    model = os.environ.get("ASE_WORKFLOWS_ESEN_MODEL")
    if not python or not model:
        pytest.skip("Set ASE_WORKFLOWS_ESEN_PYTHON and ASE_WORKFLOWS_ESEN_MODEL")
    atoms = Atoms("H2O", positions=[[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0]])
    result = run_single_point(atoms, tmp_path / "run",
                              uma_config(python, model, method="eSEN", nprocs=1))
    direct = """
import json
from ase.io import read
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit
import torch
torch.set_num_threads(1)
atoms = read(GEOMETRY)
atoms.info.update(charge=0, spin=1)
predictor = load_predict_unit(MODEL, device="cpu", inference_settings="single_point")
atoms.calc = FAIRChemCalculator(predictor, task_name="omol")
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("GEOMETRY", repr(str(result.output_dir / "geometry.json"))).replace(
        "MODEL", repr(str(Path(model).resolve())))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-5)
    assert atoms.calc is None


@pytest.mark.parametrize("task", ["omol", "omat"])
def test_installed_uma_matches_direct_calculation(tmp_path, task):
    python = os.environ.get("ASE_WORKFLOWS_UMA_PYTHON")
    model = os.environ.get("ASE_WORKFLOWS_UMA_MODEL")
    if not python or not model:
        pytest.skip("Set ASE_WORKFLOWS_UMA_PYTHON and ASE_WORKFLOWS_UMA_MODEL")
    atoms = (Atoms("H2O", positions=[[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0]])
             if task == "omol" else Atoms("Si2", positions=[[0, 0, 0], [1.3575] * 3],
                                          cell=[5.43] * 3, pbc=True))
    result = run_single_point(atoms, tmp_path / "run", uma_config(python, model, uma_task=task, nprocs=1))
    direct = """
import json
from ase.io import read
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit
import torch
torch.set_num_threads(1)
atoms = read(GEOMETRY)
if TASK == "omol":
    atoms.info.update(charge=0, spin=1)
predictor = load_predict_unit(MODEL, device="cpu", inference_settings="single_point")
atoms.calc = FAIRChemCalculator(predictor, task_name=TASK)
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("GEOMETRY", repr(str(result.output_dir / "geometry.json"))).replace(
        "TASK", repr(task)).replace("MODEL", repr(str(Path(model).resolve())))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-5)


@pytest.fixture
def fake_openmm(tmp_path, monkeypatch):
    package = tmp_path / "openmm"
    package.mkdir()
    (package / "unit.py").write_text("""\
class Unit:
    def __rmul__(self, value): return value
angstrom = Unit()
picoseconds = Unit()
kilojoules_per_mole = Unit()
def Quantity(value, units): return value
""")
    (package / "__init__.py").write_text("""\
import json
import os
from pathlib import Path

__version__ = "test-openmm"
class System:
    def __init__(self, data): self.data = data
    def getNumParticles(self): return self.data["particles"]
    def isVirtualSite(self, index): return index in self.data.get("virtual", [])
    def usesPeriodicBoundaryConditions(self): return self.data["periodic"]
class XmlSerializer:
    @staticmethod
    def deserialize(text):
        data = json.loads(text)
        return object() if data.get("wrong_type") else System(data)
class Platform:
    @staticmethod
    def getPlatformByName(name): return name
class VerletIntegrator:
    def __init__(self, step): pass
class Vec3(tuple):
    def __new__(cls, *args): return tuple.__new__(cls, args)
    def __mul__(self, other): return list(self)
class Context:
    def __init__(self, system, integrator, platform, properties):
        self.platform, self.properties, self.cell = platform, properties, None
    def setPeriodicBoxVectors(self, *vectors): self.cell = vectors
    def setPositions(self, positions): self.positions = positions.tolist()
    def getState(self, getEnergy):
        if os.environ.get("FAKE_OPENMM_FAILURE"):
            raise RuntimeError("simulated OpenMM failure")
        Path("openmm-recorded.json").write_text(json.dumps({
            "platform": self.platform, "properties": self.properties,
            "cell": self.cell, "positions": self.positions, "energy_requested": getEnergy,
        }))
        return self
    def getPotentialEnergy(self): return self
    def value_in_unit(self, units): return float(os.environ.get("FAKE_OPENMM_ENERGY", "-5.25"))
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def openmm_system(tmp_path):
    path = tmp_path / "system [test].xml"
    path.write_text(json.dumps({"particles": 2, "periodic": False}))
    return str(path)


def openmm_config(program, system, **overrides):
    values = dict(method="OpenMM", basis="none", openmm_system_path=system)
    values.update(overrides)
    return config("openmm", program, **values)


@pytest.mark.parametrize("periodic,platform", [(False, None), (True, "CPU"), (False, "Reference")])
def test_openmm_worker(tmp_path, fake_openmm, openmm_system, periodic, platform):
    from ase.units import kJ, mol

    Path(openmm_system).write_text(json.dumps({"particles": 2, "periodic": periodic}))
    atoms = Atoms("NaCl", positions=[[0.123456789012345, 0, 0], [1.5, 0, 0]],
                  cell=[[30.123456789012345, 0, 0], [1, 30, 0], [0.5, 0.5, 30]], pbc=periodic)
    atoms.set_initial_charges([0.3, -0.3])
    original = atoms.copy()
    result = run_single_point(atoms, tmp_path / "run with spaces",
                              openmm_config(sys.executable, openmm_system,
                                            openmm_platform=platform,
                                            nprocs=1 if platform == "Reference" else 2))
    recorded = json.loads((result.output_dir / "openmm-recorded.json").read_text())
    assert recorded["platform"] == (platform or "CPU")
    assert recorded["properties"] == ({} if platform == "Reference" else {"Threads": "2"})
    assert recorded["energy_requested"] is True
    assert recorded["positions"] == pytest.approx(atoms.positions, rel=0, abs=1e-15)
    if periodic:
        assert recorded["cell"] == pytest.approx(atoms.cell.array, rel=0, abs=1e-15)
    else:
        assert recorded["cell"] is None
    assert result.energy_ev == pytest.approx(-5.25 * kJ / mol)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["openmm_version"] == "test-openmm"
    assert metadata["openmm_system_sha256"] == hashlib.sha256(Path(openmm_system).read_bytes()).hexdigest()
    assert atoms.positions == pytest.approx(original.positions)
    assert atoms.get_initial_charges() == pytest.approx(original.get_initial_charges())
    assert atoms.calc is None


@pytest.mark.parametrize("overrides", [
    {"method": "LJ"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 3},
    {"openmm_system_path": None}, {"openmm_system_path": "missing.xml"},
    {"openmm_platform": "gpu"}, {"openmm_platform": "Reference", "nprocs": 2},
])
def test_openmm_invalid_settings(tmp_path, openmm_system, overrides):
    with pytest.raises(ValueError):
        run_single_point(Atoms("NaCl"), tmp_path / "run", openmm_config(sys.executable, openmm_system, **overrides))
    assert not (tmp_path / "run").exists()


def test_openmm_relative_system_path(tmp_path, fake_openmm, openmm_system, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = run_single_point(Atoms("NaCl"), "run",
                              openmm_config(sys.executable, Path(openmm_system).name))
    settings = json.loads((result.output_dir / "openmm-input.json").read_text())
    assert settings["openmm_system_path"] == openmm_system


def test_openmm_invalid_geometry(tmp_path, openmm_system):
    from ase.constraints import FixAtoms

    output = tmp_path / "run"
    atoms = Atoms("NaCl", cell=[3, 3, 3], pbc=[True, True, False])
    with pytest.raises(ValueError, match="fully periodic or nonperiodic"):
        run_single_point(atoms, output, openmm_config(sys.executable, openmm_system))
    atoms.pbc = True
    atoms.cell[0, 1] = 0.2
    with pytest.raises(ValueError, match="reduced triclinic"):
        run_single_point(atoms, output, openmm_config(sys.executable, openmm_system))
    atoms.cell[0, 1] = 0
    atoms.cell[1, 0] = 2
    with pytest.raises(ValueError, match="reduced triclinic"):
        run_single_point(atoms, output, openmm_config(sys.executable, openmm_system))
    atoms.cell[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        run_single_point(atoms, output, openmm_config(sys.executable, openmm_system))
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, openmm_config(sys.executable, openmm_system))
    with pytest.raises(ValueError, match="OpenMM-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, openmm_platform="CPU"))
    assert not output.exists()


@pytest.mark.parametrize("system_data,variable,value,message", [
    ({"particles": 3, "periodic": False}, None, None, "particle count"),
    ({"particles": 2, "periodic": True}, None, None, "periodic boundaries"),
    ({"particles": 2, "periodic": False, "virtual": [1]}, None, None, "virtual sites"),
    ({"wrong_type": True}, None, None, "must contain a System"),
    ({"particles": 2, "periodic": False}, "FAKE_OPENMM_FAILURE", "1", "simulated OpenMM failure"),
    ({"particles": 2, "periodic": False}, "FAKE_OPENMM_ENERGY", "nan", "finite energy"),
])
def test_openmm_worker_failure(tmp_path, fake_openmm, openmm_system, monkeypatch,
                               system_data, variable, value, message):
    Path(openmm_system).write_text(json.dumps(system_data))
    if variable:
        monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="OpenMM worker failed"):
        run_single_point(Atoms("NaCl"), output, openmm_config(sys.executable, openmm_system))
    assert message in (output / "openmm-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_openmm_cli(tmp_path, fake_openmm, openmm_system, capsys):
    geometry = tmp_path / "geometry.xyz"
    write(geometry, Atoms("NaCl"))
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "openmm", "--executable", sys.executable, "--method", "OpenMM",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1",
                 "--openmm-system-path", openmm_system]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("periodic", [False, True])
def test_installed_openmm_harmonic_energy(tmp_path, periodic):
    from ase.units import kJ, mol

    python = os.environ.get("ASE_WORKFLOWS_OPENMM_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_OPENMM_PYTHON to a Python with OpenMM and ASE")
    system_path = tmp_path / "system.xml"
    create_system = """
import openmm
from pathlib import Path
system = openmm.System()
system.addParticle(12)
system.addParticle(12)
force = openmm.HarmonicBondForce()
force.addBond(0, 1, 0.1, 1000)
force.setUsesPeriodicBoundaryConditions(PERIODIC)
system.addForce(force)
system.setDefaultPeriodicBoxVectors(openmm.Vec3(4, 0, 0), openmm.Vec3(0, 4, 0), openmm.Vec3(0, 0, 4))
Path(OUTPUT).write_text(openmm.XmlSerializer.serialize(system))
""".replace("PERIODIC", repr(periodic)).replace("OUTPUT", repr(str(system_path)))
    subprocess.run([python, "-c", create_system], cwd=tmp_path, check=True, capture_output=True, text=True)
    distance = 29.5 if periodic else 1.5
    atoms = Atoms("C2", positions=[[0, 0, 0], [distance, 0, 0]], cell=[30] * 3, pbc=periodic)
    result = run_single_point(atoms, tmp_path / "run", openmm_config(python, str(system_path), nprocs=1))
    assert result.energy_ev == pytest.approx(0.5 * 1000 * (0.05 ** 2) * kJ / mol, rel=1e-5)
    assert json.loads(result.metadata.read_text())["openmm_version"]


@pytest.mark.parametrize("platform,nprocs", [("CPU", 2), ("Reference", 1)])
def test_installed_openmm_tip3p_water(tmp_path, platform, nprocs):
    from ase.units import kJ, mol

    python = os.environ.get("ASE_WORKFLOWS_OPENMM_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_OPENMM_PYTHON to a Python with OpenMM and ASE")
    system_path = tmp_path / "water-system.xml"
    positions = [[0, 0, 0], [1.01, 0, 0], [-0.24, 0.93, 0]]
    create_system = """
import json
import openmm
from openmm import app, unit
from pathlib import Path
top = app.Topology()
residue = top.addResidue("HOH", top.addChain())
oxygen = top.addAtom("O", app.element.oxygen, residue)
h1 = top.addAtom("H1", app.element.hydrogen, residue)
h2 = top.addAtom("H2", app.element.hydrogen, residue)
top.addBond(oxygen, h1)
top.addBond(oxygen, h2)
system = app.ForceField("tip3p.xml").createSystem(top, nonbondedMethod=app.NoCutoff, constraints=None)
Path(OUTPUT).write_text(openmm.XmlSerializer.serialize(system))
integrator = openmm.VerletIntegrator(0.001)
context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("Reference"))
context.setPositions(unit.Quantity(POSITIONS, unit.angstrom))
energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
print(json.dumps({"energy_kj_per_mol": energy}))
""".replace("OUTPUT", repr(str(system_path))).replace("POSITIONS", repr(positions))
    process = subprocess.run([python, "-c", create_system], cwd=tmp_path, check=True,
                             capture_output=True, text=True)
    reference = json.loads(process.stdout.splitlines()[-1])["energy_kj_per_mol"] * kJ / mol
    result = run_single_point(Atoms("OH2", positions=positions), tmp_path / "run",
                              openmm_config(python, str(system_path), openmm_platform=platform, nprocs=nprocs))
    assert result.energy_ev == pytest.approx(reference, rel=1e-6, abs=1e-10)


def test_installed_openmm_rejects_virtual_sites(tmp_path):
    python = os.environ.get("ASE_WORKFLOWS_OPENMM_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_OPENMM_PYTHON to a Python with OpenMM and ASE")
    system_path = tmp_path / "virtual.xml"
    create_system = """
import openmm
from pathlib import Path
system = openmm.System()
system.addParticle(12)
system.addParticle(12)
system.addParticle(0)
system.setVirtualSite(2, openmm.TwoParticleAverageSite(0, 1, 0.5, 0.5))
Path(OUTPUT).write_text(openmm.XmlSerializer.serialize(system))
""".replace("OUTPUT", repr(str(system_path)))
    subprocess.run([python, "-c", create_system], cwd=tmp_path, check=True, capture_output=True, text=True)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="OpenMM worker failed"):
        run_single_point(Atoms("C3"), output, openmm_config(python, str(system_path), nprocs=1))
    assert "virtual sites" in (output / "openmm-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def gpaw_config(program, **overrides):
    values = dict(method="PBE", basis="grid", gpaw_vacuum=6.0, gpaw_grid_spacing=0.2)
    values.update(overrides)
    return config("gpaw", program, **values)


@pytest.mark.parametrize("charge,multiplicity", [(0, 1), (1, 2)])
def test_gpaw_worker_settings(tmp_path, molecule, fake_gpaw, monkeypatch, charge, multiplicity):
    molecule.positions += [5.0, -3.0, 2.0]
    original = molecule.positions.copy()
    molecule.set_initial_magnetic_moments([3, -3])
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(
        molecule, tmp_path / "run with spaces",
        gpaw_config(sys.executable, charge=charge, multiplicity=multiplicity),
    )
    recorded = json.loads((result.output_dir / "gpaw.log").read_text())
    settings = recorded["settings"]
    assert settings["mode"] == "fd" and settings["xc"] == "PBE"
    assert settings["h"] == 0.2 and settings["charge"] == charge
    assert settings["spinpol"] is (multiplicity > 1)
    assert settings["occupations"] == {
        "name": "fermi-dirac", "width": 0.0,
        **({"fixmagmom": True} if multiplicity > 1 else {}),
    }
    assert recorded["cell"] == pytest.approx([12, 12, 12.74])
    assert recorded["positions"][0] == pytest.approx([6, 6, 6])
    assert recorded["pbc"] == [False, False, False]
    assert sum(recorded["moments"]) == pytest.approx(multiplicity - 1)
    assert recorded["threads"] == ["2"] * 3 and os.environ["OMP_NUM_THREADS"] == "97"
    assert result.energy_ev == pytest.approx(-5.25)
    assert json.loads(result.metadata.read_text())["gpaw_version"] == "test-gpaw"
    assert molecule.positions == pytest.approx(original)
    assert molecule.get_initial_magnetic_moments().tolist() == [3, -3]
    assert molecule.calc is None


def test_gpaw_charged_multielement_geometry(tmp_path, water, fake_gpaw):
    result = run_single_point(
        water, tmp_path / "run",
        gpaw_config(sys.executable, charge=-1, multiplicity=2),
    )
    recorded = json.loads((result.output_dir / "gpaw.log").read_text())
    assert recorded["settings"]["charge"] == -1
    assert recorded["settings"]["occupations"]["fixmagmom"] is True
    assert recorded["cell"] == pytest.approx([12, 13.52, 12.59])
    assert sum(recorded["moments"]) == pytest.approx(1)
    assert read_geometry(result.output_dir / "geometry.xyz").positions == pytest.approx(water.positions)


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_GPAW_FAIL", "1", "simulated GPAW SCF failure"),
    ("FAKE_GPAW_ENERGY", "nan", "finite energy"),
    ("FAKE_GPAW_MOMENT", "0", "spin projection"),
])
def test_gpaw_worker_failure_is_reported(tmp_path, molecule, fake_gpaw, monkeypatch,
                                         variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="GPAW worker failed"):
        run_single_point(molecule, output, gpaw_config(sys.executable, charge=1, multiplicity=2))
    assert message in (output / "gpaw-worker.log").read_text()
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides,message", [
    ({"method": "HF"}, "PBE"),
    ({"basis": "plane-wave"}, "grid"),
    ({"gpaw_vacuum": None}, "gpaw_vacuum"),
    ({"gpaw_vacuum": float("inf")}, "gpaw_vacuum"),
    ({"gpaw_grid_spacing": 0}, "gpaw_grid_spacing"),
    ({"gpaw_grid_spacing": float("nan")}, "gpaw_grid_spacing"),
])
def test_gpaw_invalid_settings_are_rejected(tmp_path, molecule, overrides, message):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match=message):
        run_single_point(molecule, output, gpaw_config(sys.executable, **overrides))
    assert not output.exists()


def test_gpaw_options_are_rejected_for_other_engines(tmp_path, molecule):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="GPAW-specific"):
        run_single_point(molecule, output, config("pyscf", sys.executable, gpaw_vacuum=6))
    assert not output.exists()


def test_gpaw_cli(tmp_path, fake_gpaw, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "gpaw", "--executable", sys.executable, "--method", "PBE",
            "--basis", "grid", "--gpaw-vacuum", "6", "--gpaw-grid-spacing", "0.2",
            "--charge", "0", "--multiplicity", "1"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions,charge,multiplicity", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, 1),
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 1, 2),
    ("O2", [[0, 0, 0], [0, 0, 1.21]], 0, 3),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], -1, 2),
])
def test_installed_gpaw_matches_direct_calculation(tmp_path, symbols, positions, charge, multiplicity):
    python = os.environ.get("ASE_WORKFLOWS_GPAW_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_GPAW_PYTHON to a Python with ASE and GPAW")
    result = run_single_point(
        Atoms(symbols, positions=positions), tmp_path / "run",
        gpaw_config(python, gpaw_vacuum=4.0, gpaw_grid_spacing=0.3,
                    charge=charge, multiplicity=multiplicity, nprocs=1),
    )
    direct = """
import json
from ase import Atoms
from gpaw import GPAW
atoms = Atoms(SYMBOLS, positions=POSITIONS)
atoms.center(vacuum=4.0)
atoms.set_initial_magnetic_moments([SPIN / len(atoms)] * len(atoms))
occ = {'name': 'fermi-dirac', 'width': 0.0}
if SPIN:
    occ['fixmagmom'] = True
atoms.calc = GPAW(mode='fd', xc='PBE', h=0.3, charge=CHARGE,
                  spinpol=bool(SPIN), occupations=occ, symmetry='off', txt=None)
energy = atoms.get_potential_energy()
print(json.dumps({'energy': energy, 'moment': atoms.get_magnetic_moment() if SPIN else 0}))
""".replace("SYMBOLS", repr(symbols)).replace("POSITIONS", repr(positions))
    direct = direct.replace("SPIN", str(multiplicity - 1)).replace("CHARGE", str(charge))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run(
        [python, "-c", direct], cwd=tmp_path, env=env, text=True, capture_output=True, check=True,
    )
    reference = json.loads(process.stdout.splitlines()[-1])
    assert result.energy_ev == pytest.approx(reference["energy"], abs=1e-6)
    assert reference["moment"] == pytest.approx(multiplicity - 1, abs=1e-6)


@pytest.mark.parametrize("method,symbols,charge,multiplicity,reference,xc", [
    ("HF", "H2", 0, 1, "RHF", None),
    ("HF", "He", 1, 2, "UHF", None),
    ("pbe", "H2", 0, 1, "RKS", "PBE"),
    ("B3LYP", "H", 0, 2, "UKS", "B3LYP"),
])
def test_pyscf_worker_settings(tmp_path, fake_pyscf, method, symbols, charge,
                               multiplicity, reference, xc):
    atoms = Atoms(symbols)
    atoms.positions = [[0, 0, index * 0.74] for index in range(len(atoms))]
    atoms.set_initial_magnetic_moments([1] * len(atoms))
    result = run_single_point(
        atoms, tmp_path / "run with spaces",
        config("pyscf", sys.executable, method=method, charge=charge,
               multiplicity=multiplicity),
    )
    recorded = json.loads((result.output_dir / "pyscf.log").read_text())
    metadata = json.loads(result.metadata.read_text())
    assert recorded["reference"] == reference
    assert recorded["xc"] == xc
    assert recorded["charge"] == charge
    assert recorded["spin"] == multiplicity - 1
    assert recorded["basis"] == "STO-3G"
    assert recorded["threads"] == 2
    assert recorded["unit"] == "Angstrom"
    assert len(recorded["atom"]) == len(atoms)
    assert result.energy_ev == pytest.approx(-1.1 * Hartree)
    assert metadata["pyscf_version"] == "test-pyscf"
    assert metadata["resolved_executable"] == str(Path(sys.executable).absolute())
    assert atoms.calc is None
    assert atoms.get_initial_magnetic_moments().tolist() == [1] * len(atoms)


def test_pyscf_charged_multielement_geometry(tmp_path, water, fake_pyscf):
    result = run_single_point(
        water, tmp_path / "run",
        config("pyscf", sys.executable, method="B3LYP", basis="6-31G",
               charge=-1, multiplicity=2, nprocs=3),
    )
    recorded = json.loads((result.output_dir / "pyscf.log").read_text())
    assert recorded["reference"] == "UKS" and recorded["xc"] == "B3LYP"
    assert recorded["charge"] == -1 and recorded["spin"] == 1
    assert recorded["basis"] == "6-31G" and recorded["threads"] == 3
    assert [atom[0] for atom in recorded["atom"]] == ["O", "H", "H"]
    assert [atom[1] for atom in recorded["atom"]] == pytest.approx(water.positions)


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_PYSCF_UNCONVERGED", "1", "did not converge"),
    ("FAKE_PYSCF_ENERGY", "nan", "finite energy"),
])
def test_pyscf_worker_failure_is_reported(tmp_path, molecule, fake_pyscf, monkeypatch,
                                          variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="PySCF worker failed"):
        run_single_point(molecule, output, config("pyscf", sys.executable))
    assert message in (output / "pyscf-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_pyscf_unsupported_method_is_rejected(tmp_path, molecule):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="PySCF method"):
        run_single_point(molecule, output, config("pyscf", sys.executable, method="MP2"))
    assert not output.exists()


@pytest.mark.parametrize("method,charge,multiplicity", [
    ("HF", 0, 1), ("pbe", 1, 2), ("B3LYP", -1, 2),
])
def test_dftd4_correction(tmp_path, fake_pyscf, fake_dftd4, method, charge, multiplicity):
    atoms = Atoms("H2", positions=[[0.123456789123456, 0, 0], [0, 0, 0.741234567891234]])
    atoms.set_initial_charges([0.75, -0.75])
    output = tmp_path / "run with spaces"
    result = run_single_point(
        atoms, output, config("pyscf", sys.executable, method=method, charge=charge,
                              multiplicity=multiplicity, dftd4_python=sys.executable))
    recorded = json.loads((output / "dftd4-recorded.json").read_text())
    base = json.loads((output / "pyscf.log").read_text())
    metadata = json.loads(result.metadata.read_text())
    assert recorded["method"] == method.lower() and recorded["charge"] == charge
    assert recorded["symbols"] == ["H", "H"]
    assert recorded["positions"] == [atom[1] for atom in base["atom"]]
    assert recorded["environment"] == ["2"] * 3
    assert atoms.get_initial_charges() == pytest.approx([0.75, -0.75])
    assert result.energy_ev == pytest.approx(-1.1 * Hartree - 0.125)
    assert metadata["base_energy_ev"] == pytest.approx(-1.1 * Hartree)
    assert metadata["dftd4_energy_ev"] == -0.125
    assert metadata["dftd4_version"] == "test-dftd4"
    assert metadata["dftd4_resolved_python"] == str(Path(sys.executable).absolute())


@pytest.mark.parametrize("engine,output", [
    ("gaussian", GAUSSIAN_OUTPUT), ("orca", ORCA_OUTPUT),
    ("nwchem", NWCHEM_OUTPUT), ("psi4", None),
])
def test_dftd4_other_supported_bases(tmp_path, molecule, fake_psi4, fake_dftd4, engine, output):
    program = executable(tmp_path, output) if output is not None else sys.executable
    result = run_single_point(molecule, tmp_path / "run", config(
        engine, program, nprocs=1, dftd4_python=sys.executable))
    assert result.energy_ev == pytest.approx(-1.1 * Hartree - 0.125)
    assert json.loads(result.metadata.read_text())["dftd4_energy_ev"] == -0.125


@pytest.mark.parametrize("engine,method", [
    ("xtb", "GFN2-xTB"), ("uma", "UMA"), ("pyscf", "B3LYP-D4"), ("orca", "wB97X-D"),
])
def test_dftd4_rejects_unsupported_base(tmp_path, molecule, engine, method):
    with pytest.raises(ValueError, match="DFT-D4"):
        run_single_point(molecule, tmp_path / "run", config(
            engine, sys.executable, method=method, dftd4_python=sys.executable))
    assert not (tmp_path / "run").exists()


def test_dftd4_rejects_missing_python(tmp_path, molecule):
    with pytest.raises(FileNotFoundError, match="DFT-D4 Python interpreter"):
        run_single_point(molecule, tmp_path / "run",
                         config("pyscf", sys.executable, dftd4_python=str(tmp_path / "missing")))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_DFTD4_FAILURE", "1", "simulated DFT-D4 failure"),
    ("FAKE_DFTD4_ENERGY", "nan", "finite energy"),
])
def test_dftd4_failure(tmp_path, molecule, fake_pyscf, fake_dftd4, monkeypatch,
                       variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="DFT-D4 worker failed"):
        run_single_point(molecule, output, config("pyscf", sys.executable, dftd4_python=sys.executable))
    assert message in (output / "dftd4-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_dftd4_not_run_after_base_failure(tmp_path, molecule, fake_pyscf, fake_dftd4, monkeypatch):
    monkeypatch.setenv("FAKE_PYSCF_UNCONVERGED", "1")
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="PySCF worker failed"):
        run_single_point(molecule, output, config("pyscf", sys.executable, dftd4_python=sys.executable))
    assert not (output / "dftd4-worker.log").exists()
    assert not (output / "metadata.json").exists()


def test_dftd4_cli(tmp_path, fake_pyscf, fake_dftd4, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "pyscf", "--executable", sys.executable, "--method", "PBE",
            "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1",
            "--dftd4-python", sys.executable]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "dftd4-recorded.json").read_text())["method"] == "pbe"


@pytest.mark.parametrize("symbols,positions,charge,method", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, "HF"),
    ("HeH", [[0, 0, 0], [0, 0, 0.8]], 1, "PBE"),
])
def test_installed_dftd4_matches_pyscf_plugin(tmp_path, symbols, positions, charge, method):
    python = os.environ.get("ASE_WORKFLOWS_DFTD4_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_DFTD4_PYTHON to a Python with ASE, PySCF, and dftd4")
    atoms = Atoms(symbols, positions=positions)
    result = run_single_point(atoms, tmp_path / "run", config(
        "pyscf", python, method=method, charge=charge, nprocs=1, dftd4_python=python))
    direct = """
import json
from pyscf import dft, gto, lib, scf
from dftd4.pyscf import energy, DFTD4Dispersion
from ase.units import Hartree
lib.num_threads(1)
mol = gto.M(atom=ATOMS, basis="sto-3g", charge=CHARGE, spin=0, verbose=0)
mf = scf.RHF(mol) if METHOD == "HF" else dft.RKS(mol)
if METHOD != "HF":
    mf.xc = METHOD
total = energy(mf).kernel()
correction = DFTD4Dispersion(mol, xc=METHOD).kernel()[0]
print(json.dumps({"total": float(total * Hartree), "correction": float(correction * Hartree)}))
""".replace("ATOMS", repr(list(zip(atoms.get_chemical_symbols(), positions)))).replace(
        "CHARGE", repr(charge)).replace("METHOD", repr(method))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    reference = json.loads(process.stdout.splitlines()[-1])
    metadata = json.loads(result.metadata.read_text())
    assert result.energy_ev == pytest.approx(reference["total"], abs=1e-7)
    assert metadata["dftd4_energy_ev"] == pytest.approx(reference["correction"], abs=1e-9)


def test_pyscf_cli(tmp_path, fake_pyscf, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "pyscf", "--executable", sys.executable, "--method", "HF",
            "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("method,symbols,charge,multiplicity,energy_hartree", [
    ("HF", "H2", 0, 1, -1.1167593),
    ("HF", "H", 0, 2, -0.4665818),
    ("HF", "He", 1, 2, -1.9317485),
    ("PBE", "H2", 0, 1, -1.1520728),
    ("B3LYP", "H", 0, 2, -0.4675326),
])
def test_installed_pyscf(tmp_path, method, symbols, charge, multiplicity, energy_hartree):
    python = os.environ.get("ASE_WORKFLOWS_PYSCF_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_PYSCF_PYTHON to a Python with ASE and PySCF")
    atoms = Atoms(symbols)
    atoms.positions = [[0, 0, index * 0.74] for index in range(len(atoms))]
    result = run_single_point(
        atoms, tmp_path / "run",
        config("pyscf", python, method=method, charge=charge,
               multiplicity=multiplicity, nprocs=1),
    )
    assert result.energy_ev / Hartree == pytest.approx(energy_hartree, abs=1e-4)
    log = (result.output_dir / "pyscf.log").read_text()
    assert "converged SCF energy" in log
    assert f"[INPUT] charge = {charge}" in log
    assert f"[INPUT] spin (= nelec alpha-beta = 2S) = {multiplicity - 1}" in log
    if method != "HF":
        assert f"XC functionals = {method}" in log
    assert (result.output_dir / "pyscf.chk").exists()


@pytest.mark.parametrize("symbols,charge,multiplicity,reference", [
    ("H2", 0, 1, "rhf"),
    ("H", 0, 2, "uhf"),
    ("He", 1, 2, "uhf"),
])
def test_psi4_adapter_in_separate_process(
    tmp_path, fake_psi4, symbols, charge, multiplicity, reference
):
    atoms = Atoms(symbols)
    atoms.positions = [[0, 0, index * 0.74] for index in range(len(atoms))]
    atoms.set_initial_magnetic_moments([1] * len(atoms))
    result = run_single_point(
        atoms, tmp_path / "run with spaces",
        config("psi4", sys.executable, charge=charge, multiplicity=multiplicity)
    )
    recorded = json.loads((result.output_dir / "calculation.dat").read_text().splitlines()[0])
    metadata = json.loads(result.metadata.read_text())
    assert recorded["method"] == "HF/STO-3G"
    assert recorded["threads"] == 2
    assert recorded["reference"] == reference
    assert f"{charge} {multiplicity}" in recorded["geometry"]
    assert result.energy_ev == pytest.approx(-1.1 * Hartree)
    assert metadata["psi4_version"] == "test-version"
    assert metadata["resolved_executable"] == str(Path(sys.executable).absolute())
    assert metadata["ase_version"]
    assert atoms.calc is None


def test_psi4_charged_multielement_geometry(tmp_path, water, fake_psi4):
    result = run_single_point(
        water, tmp_path / "run",
        config("psi4", sys.executable, method="B3LYP", basis="6-31G",
               charge=-1, multiplicity=2, nprocs=3),
    )
    recorded = json.loads((result.output_dir / "calculation.dat").read_text().splitlines()[0])
    assert recorded["method"] == "B3LYP/6-31G"
    assert recorded["threads"] == 3 and recorded["reference"] == "uhf"
    assert "-1 2" in recorded["geometry"] and "units angstrom" in recorded["geometry"]
    rows = [line.split() for line in recorded["geometry"].splitlines()
            if line.split() and line.split()[0] in ("O", "H")]
    assert [row[0] for row in rows] == ["O", "H", "H"]
    assert [[float(value) for value in row[1:]] for row in rows] == pytest.approx(water.positions)


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_PSI4_FAIL", "1", "simulated Psi4 failure"),
    ("FAKE_PSI4_ENERGY", "nan", "finite energy"),
])
def test_psi4_worker_failure_is_reported(tmp_path, molecule, fake_psi4, monkeypatch,
                                         variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Psi4 worker failed"):
        run_single_point(molecule, output, config("psi4", sys.executable))
    assert message in (output / "psi4-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_psi4_cli(tmp_path, fake_psi4, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "psi4", "--executable", sys.executable, "--method", "HF",
            "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,multiplicity,reference,energy_hartree", [
    ("H2", 1, "RHF Reference", -1.11678),
    ("H", 2, "UHF Reference", -0.46658),
])
def test_installed_psi4(tmp_path, symbols, multiplicity, reference, energy_hartree):
    python = os.environ.get("ASE_WORKFLOWS_PSI4_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_PSI4_PYTHON to a Python with ASE and Psi4")
    atoms = Atoms(symbols)
    atoms.positions = [[0, 0, index * 0.74] for index in range(len(atoms))]
    result = run_single_point(
        atoms, tmp_path / "run", config("psi4", python, multiplicity=multiplicity, nprocs=1)
    )
    assert result.energy_ev / Hartree == pytest.approx(energy_hartree, abs=5e-5)
    log = (result.output_dir / "calculation.dat").read_text()
    assert reference in log
    assert f"Multiplicity = {multiplicity}" in log


@pytest.mark.parametrize("engine,output,input_file", [
    ("gaussian", GAUSSIAN_OUTPUT, "calculation.com"),
    ("orca", ORCA_OUTPUT, "orca.inp"),
])
def test_real_ase_adapter_with_simulated_engine(tmp_path, molecule, engine, output, input_file):
    program = executable(tmp_path, output)
    result = run_single_point(molecule, tmp_path / "run", config(engine, program))
    data = json.loads(result.metadata.read_text())
    assert result.energy_ev == pytest.approx(-1.1 * Hartree)
    assert data["energy_ev"] == result.energy_ev
    assert data["settings"]["charge"] == 0
    assert data["settings"]["multiplicity"] == 1
    assert "cp2k_vacuum" not in data["settings"]
    assert "vasp_vacuum" not in data["settings"]
    assert data["resolved_executable"] == program
    content = (result.output_dir / input_file).read_text()
    assert "HF" in content and "STO-3G" in content
    assert molecule.calc is None
    assert (result.output_dir / "geometry.xyz").exists()


@pytest.mark.parametrize("engine,output,input_file", [
    ("gaussian", GAUSSIAN_OUTPUT, "calculation.com"),
    ("orca", ORCA_OUTPUT, "orca.inp"),
])
def test_ase_adapter_charged_multielement_input(tmp_path, water, engine, output, input_file):
    program = executable(tmp_path, output)
    result = run_single_point(
        water, tmp_path / "run",
        config(engine, program, method="B3LYP", basis="6-31G", charge=-1, multiplicity=2, nprocs=3),
    )
    content = (result.output_dir / input_file).read_text().lower()
    assert "b3lyp" in content and "6-31g" in content
    assert re.search(r"-1\s+2", content)
    assert re.search(r"nproc(?:shared|s)\s*[= ]\s*3", content)
    assert re.search(r"(?m)^\s*o\s+", content)
    assert len(re.findall(r"(?m)^\s*h\s+", content)) == 2
    assert read_geometry(result.output_dir / "geometry.xyz").positions == pytest.approx(water.positions)


def test_gaussian_missing_termination_does_not_report_success(tmp_path, molecule):
    program = executable(tmp_path, GAUSSIAN_OUTPUT.replace("Normal termination of Gaussian", "aborted"))
    with pytest.raises(RuntimeError, match="normal termination"):
        run_single_point(molecule, tmp_path / "run", config("gaussian", program))
    assert not (tmp_path / "run" / "metadata.json").exists()


def test_nonfinite_orca_energy_is_rejected(tmp_path, molecule):
    output = ORCA_OUTPUT.replace("-1.100000", "-1.100000 Wavefunction not fully converged")
    program = executable(tmp_path, output)
    with pytest.raises(RuntimeError, match="finite energy"):
        run_single_point(molecule, tmp_path / "run", config("orca", program))
    assert not (tmp_path / "run" / "metadata.json").exists()


@pytest.mark.parametrize("method,charge,multiplicity", [
    ("HF", 0, 1), ("PBE", 1, 2), ("B3LYP", -1, 2),
])
def test_qchem_single_point(tmp_path, water, fake_qchem, monkeypatch, method, charge, multiplicity):
    water.positions += [5.123456789, -3.0, 2.0]
    original = water.positions.copy()
    water.set_initial_magnetic_moments([2, -1, -1])
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(
        water, tmp_path / "run with spaces",
        config("qchem", fake_qchem, method=method, basis="6-31G",
               charge=charge, multiplicity=multiplicity, nprocs=3),
    )
    content = (result.output_dir / "qchem.in").read_text()
    assert f"METHOD {method}" in content and "BASIS 6-31G" in content
    assert f"{charge} {multiplicity}" in content and "JOBTYPE SP" in content
    assert f"UNRESTRICTED {'true' if multiplicity > 1 else 'false'}" in content
    assert "SYM_IGNORE TRUE" in content
    rows = [line.split() for line in content.splitlines()
            if line.split() and line.split()[0] in ("O", "H")]
    assert [row[0] for row in rows] == ["O", "H", "H"]
    assert [[float(value) for value in row[1:]] for row in rows] == pytest.approx(original, abs=1e-12, rel=0)
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["-nt", "3", "qchem.in", "qchem.out"], "threads": ["3"] * 3,
    }
    assert os.environ["OMP_NUM_THREADS"] == "97"
    assert result.energy_ev == pytest.approx(-1.1000000123 * Hartree)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["qchem_version"] == "6.2"
    assert metadata["settings"]["engine"] == "qchem"
    assert "espresso_vacuum" not in metadata["settings"]
    assert "lammps_epsilon" not in metadata["settings"]
    assert read_geometry(result.output_dir / "geometry.xyz").positions == pytest.approx(original, abs=1e-8)
    assert water.positions == pytest.approx(original)
    assert water.get_initial_magnetic_moments().tolist() == [2, -1, -1]
    assert water.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-output", "did not produce output"),
    ("missing-termination", "normal termination"), ("unconverged", "SCF convergence"),
    ("alpha-error", "SCF convergence"),
    ("missing-convergence", "SCF convergence"), ("missing-energy", "one final energy"),
    ("duplicate-energy", "one final energy"), ("invalid", "invalid energy"),
    ("nan", "finite energy"), ("missing-version", "version"),
])
def test_qchem_failures_are_reported(tmp_path, molecule, fake_qchem, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_QCHEM_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule, output, config("qchem", fake_qchem))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "MP2"}, {"basis": "gen"}, {"basis": "mixed"},
])
def test_qchem_unsupported_settings_are_rejected(tmp_path, molecule, fake_qchem, overrides):
    with pytest.raises(ValueError, match="Q-Chem"):
        run_single_point(molecule, tmp_path / "run", config("qchem", fake_qchem, **overrides))
    assert not (tmp_path / "run").exists()


def test_qchem_cli(tmp_path, fake_qchem, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "qchem", "--executable", fake_qchem, "--method", "HF",
            "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


def lammps_config(program, **overrides):
    values = dict(method="LJ", basis="none", nprocs=1,
                  lammps_epsilon=0.0103, lammps_sigma=3.4, lammps_cutoff=8.5)
    values.update(overrides)
    return config("lammps", program, **values)


@pytest.mark.parametrize("symbols,positions", [
    ("Na", [[0, 0, 0]]),
    ("Ar3", [[2.3, -3.2, 1.1], [6.1, -3.2, 1.1], [2.3, 1.3, 1.1]]),
])
def test_lammps_single_point(tmp_path, fake_lammps, monkeypatch, symbols, positions):
    atoms = Atoms(symbols, positions=positions)
    original = atoms.positions.copy()
    atoms.set_initial_charges([0.3] * len(atoms))
    atoms.set_initial_magnetic_moments([1] * len(atoms))
    monkeypatch.setenv("OMP_NUM_THREADS", "97")
    result = run_single_point(atoms, tmp_path / "run with spaces", lammps_config(fake_lammps))
    script = (result.output_dir / "lammps.in").read_text()
    assert "units metal" in script and "boundary f f f" in script
    assert "pair_style lj/cut 8.5" in script
    assert "pair_coeff 1 1 " in script and "pair_modify shift no tail no" in script
    assert "thermo_modify norm no" in script and "run 0" in script
    recorded = read(result.output_dir / "lammps.data", format="lammps-data", atom_style="atomic")
    assert recorded.positions - recorded.positions[0] == pytest.approx(
        atoms.positions - atoms.positions[0], abs=1e-12
    )
    assert json.loads((result.output_dir / "arguments.json").read_text()) == {
        "args": ["-in", "lammps.in", "-log", "none"], "threads": ["1"] * 3,
    }
    assert os.environ["OMP_NUM_THREADS"] == "97"
    assert result.energy_ev == pytest.approx(-0.012345)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["lammps_version"] == "22 Jul 2025 - Update 6"
    assert metadata["settings"]["lammps_epsilon"] == 0.0103
    assert "espresso_vacuum" not in metadata["settings"]
    assert atoms.positions == pytest.approx(original)
    assert atoms.get_initial_charges().tolist() == [0.3] * len(atoms)
    assert atoms.get_initial_magnetic_moments().tolist() == [1] * len(atoms)
    assert atoms.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-version", "version"),
    ("missing-completion", "completion"), ("missing-energy", "one potential energy"),
    ("duplicate-energy", "one potential energy"), ("invalid", "invalid energy"),
    ("nan", "finite energy"),
])
def test_lammps_failures_are_reported(tmp_path, fake_lammps, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_LAMMPS_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(Atoms("Ar"), output, lammps_config(fake_lammps))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "EAM"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 2},
    {"nprocs": 2}, {"lammps_epsilon": None}, {"lammps_sigma": 0},
    {"lammps_cutoff": -1}, {"lammps_epsilon": True}, {"lammps_sigma": float("nan")},
    {"lammps_cutoff": float("inf")}, {"lammps_cutoff": 1e308},
])
def test_lammps_invalid_settings_are_rejected(tmp_path, fake_lammps, overrides):
    with pytest.raises(ValueError):
        run_single_point(Atoms("Ar"), tmp_path / "run", lammps_config(fake_lammps, **overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("atoms,overrides,message", [
    (Atoms("ArNe", positions=[[0, 0, 0], [1, 0, 0]]), {}, "single element"),
    (Atoms("Ar2", positions=[[0, 0, 0], [0, 0, 0]]), {}, "overlap"),
    (Atoms("Ar2", positions=[[0, 0, 0], [1, 0, 0]]), {"lammps_cutoff": 1e16}, "precision"),
])
def test_lammps_invalid_geometries_are_rejected(tmp_path, fake_lammps, atoms, overrides, message):
    with pytest.raises(ValueError, match=message):
        run_single_point(atoms, tmp_path / "run", lammps_config(fake_lammps, **overrides))
    assert not (tmp_path / "run").exists()


def aimnet2_config(program, model, **overrides):
    values = dict(method="AIMNet2", basis="none", aimnet2_model_path=str(model))
    values.update(overrides)
    return config("aimnet2", program, **values)


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "STO-3G"}, {"multiplicity": 3},
    {"aimnet2_device": "gpu"}, {"aimnet2_model_path": "missing.pt"},
])
def test_aimnet2_invalid_settings(tmp_path, overrides):
    model = tmp_path / "model.pt"
    model.write_text("model")
    with pytest.raises(ValueError):
        run_single_point(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.9]]),
                         tmp_path / "run", aimnet2_config(sys.executable, model, **overrides))
    assert not (tmp_path / "run").exists()


def test_aimnet2_invalid_geometry_and_other_engine(tmp_path):
    model = tmp_path / "model.pt"
    model.write_text("model")
    output = tmp_path / "run"
    cfg = aimnet2_config(sys.executable, model)
    for atoms in (Atoms("Na2"), Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.79]]),
                  Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.9]], pbc=True)):
        with pytest.raises(ValueError):
            run_single_point(atoms, output, cfg)
    with pytest.raises(ValueError, match="AIMNet2-specific"):
        run_single_point(Atoms("H2"), output, config("pyscf", sys.executable, aimnet2_device="cpu"))
    assert not output.exists()


def test_aimnet2_worker_and_failures(tmp_path, monkeypatch):
    from ase.calculators.calculator import Calculator, all_changes

    calls = {}

    class Base:
        def __init__(self, path, device):
            calls.update(path=path, device=device)

    class CalculatorStub(Calculator):
        implemented_properties = ["energy"]

        def __init__(self, base, charge, mult):
            super().__init__()
            calls.update(charge=charge, mult=mult)

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            calls.update(positions=atoms.positions.copy(), info=atoms.info.copy())
            if calls.get("mutate"):
                Path(calls["path"]).write_text("changed")
            self.results["energy"] = calls.get("energy", -2.0)

    monkeypatch.setitem(sys.modules, "aimnet", types.ModuleType("aimnet"))
    monkeypatch.setitem(sys.modules, "aimnet.calculators", types.SimpleNamespace(
        AIMNet2ASE=CalculatorStub, AIMNet2Calculator=Base))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        set_num_threads=lambda count: calls.update(threads=count)))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src" / "ase_calculator_workflows"))
    worker = importlib.import_module("ase_calculator_workflows._aimnet2_worker")
    monkeypatch.setattr(worker, "version", lambda name: "0.2.6")
    model = tmp_path / "model.pt"
    model.write_text("model")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    monkeypatch.setattr(worker, "MODEL_CHECKSUMS", {digest})
    (tmp_path / "aimnet2-input.json").write_text(json.dumps({
        "aimnet2_model_path": str(model), "aimnet2_device": "cpu",
        "nprocs": 2, "charge": 1, "multiplicity": 1,
    }))
    write(tmp_path / "geometry.xyz", Atoms("H", positions=[[0.125, 0, 0]]), format="xyz")
    worker.main(tmp_path)
    assert calls["charge"] == 1 and calls["mult"] == 1 and calls["threads"] == 2
    assert calls["device"] == "cpu" and calls["info"] == {}
    assert calls["positions"][0].tolist() == pytest.approx([0.125, 0, 0])
    assert json.loads((tmp_path / "aimnet2-result.json").read_text())["model_sha256"] == digest
    monkeypatch.setattr(worker, "version", lambda name: "0.3.0")
    with pytest.raises(RuntimeError, match="0.2.6"):
        worker.main(tmp_path)
    monkeypatch.setattr(worker, "version", lambda name: "0.2.6")
    calls["energy"] = float("nan")
    with pytest.raises(RuntimeError, match="finite energy"):
        worker.main(tmp_path)
    calls["energy"] = -2.0
    calls["mutate"] = True
    with pytest.raises(RuntimeError, match="model changed"):
        worker.main(tmp_path)
    with pytest.raises(RuntimeError, match="official"):
        worker.main(tmp_path)


def test_aimnet2_cli_and_worker_dispatch(tmp_path, monkeypatch, capsys):
    model = tmp_path / "model.pt"
    model.write_text("model")
    geometry = tmp_path / "water.xyz"
    write(geometry, Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]]))

    def fake_run(command, *, cwd, env, stdout, stderr, check):
        assert Path(command[1]).name == "_aimnet2_worker.py"
        settings = json.loads((cwd / "aimnet2-input.json").read_text())
        assert settings["aimnet2_model_path"] == str(model)
        assert settings["aimnet2_device"] == "cpu"
        assert settings["charge"] == 0 and settings["multiplicity"] == 1
        assert env["OMP_NUM_THREADS"] == "2"
        (cwd / "aimnet2-result.json").write_text(json.dumps({
            "energy_ev": -2.0, "ase_version": ase.__version__,
            "aimnet2_version": "0.2.6", "model_sha256": "a" * 64,
        }))

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "aimnet2", "--executable", sys.executable,
                 "--method", "AIMNet2", "--basis", "none", "--charge", "0",
                 "--multiplicity", "1", "--aimnet2-model-path", str(model),
                 "--aimnet2-device", "cpu", "--nprocs", "2"]) == 0
    assert "Energy:" in capsys.readouterr().out
    metadata = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert metadata["aimnet2_version"] == "0.2.6"
    assert metadata["aimnet2_model_sha256"] == "a" * 64


@pytest.mark.parametrize("charge", [0, 1])
def test_installed_aimnet2_matches_direct_calculation(tmp_path, charge):
    python = os.environ.get("ASE_WORKFLOWS_AIMNET2_PYTHON")
    model = os.environ.get("ASE_WORKFLOWS_AIMNET2_MODEL")
    if not python or not model:
        pytest.skip("Set ASE_WORKFLOWS_AIMNET2_PYTHON and ASE_WORKFLOWS_AIMNET2_MODEL")
    atoms = Atoms("OH3" if charge else "OH2", positions=(
        [[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0], [0, -0.8, 0.6]]
        if charge else [[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0]]))
    atoms.info["charge"] = -100
    result = run_single_point(atoms, tmp_path / "run", aimnet2_config(python, model, charge=charge, nprocs=1))
    direct = """
import json
from ase import Atoms
from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator
atoms = Atoms(SYMBOLS, positions=POSITIONS)
atoms.calc = AIMNet2ASE(AIMNet2Calculator(MODEL, device="cpu"), charge=CHARGE)
print(json.dumps({"energy": atoms.get_potential_energy()}))
""".replace("SYMBOLS", repr(atoms.get_chemical_symbols())).replace("POSITIONS", repr(atoms.positions.tolist())) \
    .replace("MODEL", repr(str(Path(model).resolve()))).replace("CHARGE", repr(charge))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-6)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["aimnet2_model_sha256"] == hashlib.sha256(Path(model).read_bytes()).hexdigest()
    assert metadata["settings"]["charge"] == charge and atoms.info["charge"] == -100 and atoms.calc is None


def test_lammps_options_are_rejected_for_other_engines(tmp_path, molecule):
    with pytest.raises(ValueError, match="LAMMPS-specific"):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable, lammps_sigma=3.4))


def test_lammps_cli(tmp_path, fake_lammps, capsys):
    xyz = tmp_path / "ar.xyz"
    xyz.write_text("2\nargon\nAr 0 0 0\nAr 0 0 4\n")
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "lammps", "--executable", fake_lammps, "--method", "LJ",
            "--basis", "none", "--charge", "0", "--multiplicity", "1",
            "--lammps-epsilon", "0.0103", "--lammps-sigma", "3.4", "--lammps-cutoff", "8.5"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions,epsilon,sigma,cutoff", [
    ("Na", [[0, 0, 0]], 0.01, 3.0, 8.0),
    ("Ar2", [[0, 0, 0], [2.9, 0, 0]], 0.01, 3.0, 8.0),
    ("Ar2", [[0, 0, 0], [3.0 * 2**(1/6), 0, 0]], 0.01, 3.0, 8.0),
    ("Ar2", [[0, 0, 0], [8, 0, 0]], 0.01, 3.0, 8.0),
    ("Ar3", [[-2, 1, 0], [1.5, 1, 0], [-2, 4.5, 0]], 0.02, 2.8, 6.0),
])
def test_installed_lammps(tmp_path, symbols, positions, epsilon, sigma, cutoff):
    program = os.environ.get("ASE_WORKFLOWS_LAMMPS_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_LAMMPS_EXECUTABLE to a LAMMPS executable")
    atoms = Atoms(symbols, positions=positions)
    result = run_single_point(
        atoms, tmp_path / "run with spaces",
        lammps_config(program, lammps_epsilon=epsilon, lammps_sigma=sigma, lammps_cutoff=cutoff),
    )
    expected = 0.0
    for i in range(len(atoms)):
        for j in range(i):
            distance = atoms.get_distance(i, j)
            if distance < cutoff:
                ratio = sigma / distance
                expected += 4 * epsilon * (ratio**12 - ratio**6)
    assert result.energy_ev == pytest.approx(expected, abs=1e-12)
    assert json.loads(result.metadata.read_text())["lammps_version"]


@pytest.mark.parametrize("method,expected", [
    ("HF", ("task scf energy", "rhf")),
    ("PBE", ("task dft energy", "xc xpbe96 cpbe96")),
    ("B3LYP", ("task dft energy", "xc b3lyp")),
])
def test_nwchem_adapter_with_simulated_engine(tmp_path, molecule, method, expected):
    output = NWCHEM_OUTPUT if method == "HF" else NWCHEM_OUTPUT.replace("SCF", "DFT")
    program = executable(tmp_path, output)
    result = run_single_point(molecule, tmp_path / "run",
                              config("nwchem", program, method=method, nprocs=1))
    content = (result.output_dir / "calculation.nwi").read_text().lower()
    assert all(value in content for value in expected)
    assert "sto-3g" in content
    assert result.energy_ev == pytest.approx(-1.1 * Hartree)
    assert json.loads(result.metadata.read_text())["settings"]["engine"] == "nwchem"


@pytest.mark.parametrize("method,expected", [("HF", ("uhf", "nopen 1")),
                                              ("PBE", ("odft", "mult 2"))])
def test_nwchem_open_shell_input(tmp_path, method, expected):
    atom = Atoms("H", positions=[[0, 0, 0]])
    program = executable(tmp_path, NWCHEM_OUTPUT)
    result = run_single_point(atom, tmp_path / "run",
                              config("nwchem", program, method=method, multiplicity=2, nprocs=1))
    content = (result.output_dir / "calculation.nwi").read_text().lower()
    assert all(value in content for value in expected)


def test_nwchem_charged_multielement_input(tmp_path, water):
    program = executable(tmp_path, NWCHEM_OUTPUT.replace("SCF", "DFT"))
    result = run_single_point(
        water, tmp_path / "run",
        config("nwchem", program, method="B3LYP", basis="6-31G", charge=-1, multiplicity=2, nprocs=1),
    )
    content = (result.output_dir / "calculation.nwi").read_text().lower()
    assert re.search(r"(?m)^\s*charge\s+-1\s*$", content)
    assert "xc b3lyp" in content and "mult 2" in content and "odft" in content
    assert re.search(r"(?m)^\s*o\s+", content)
    assert len(re.findall(r"(?m)^\s*h\s+", content)) == 2


def test_nwchem_missing_termination_is_rejected(tmp_path, molecule):
    program = executable(tmp_path, NWCHEM_OUTPUT.replace("Total times  cpu:", "aborted"))
    with pytest.raises(RuntimeError, match="normal termination"):
        run_single_point(molecule, tmp_path / "run", config("nwchem", program, nprocs=1))
    assert not (tmp_path / "run" / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [{"nprocs": 2}, {"nprocs": 1, "method": "MP2"}])
def test_nwchem_unsupported_settings_are_rejected(tmp_path, molecule, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", config("nwchem", sys.executable, **overrides))
    assert not (tmp_path / "run").exists()


def test_nwchem_output_path_with_whitespace_is_rejected(tmp_path, molecule):
    with pytest.raises(ValueError, match="output paths"):
        run_single_point(molecule, tmp_path / "run with spaces",
                         config("nwchem", sys.executable, nprocs=1))
    assert not (tmp_path / "run with spaces").exists()


def test_nwchem_cli(tmp_path, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    program = executable(tmp_path, NWCHEM_OUTPUT)
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "nwchem", "--executable", program, "--method", "HF",
            "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("engine,env_var", [
    ("gaussian", "ASE_WORKFLOWS_GAUSSIAN_EXECUTABLE"),
    ("orca", "ASE_WORKFLOWS_ORCA_EXECUTABLE"),
    ("nwchem", "ASE_WORKFLOWS_NWCHEM_EXECUTABLE"),
    ("psi4", "ASE_WORKFLOWS_PSI4_PYTHON"),
    ("pyscf", "ASE_WORKFLOWS_PYSCF_PYTHON"),
    ("qchem", "ASE_WORKFLOWS_QCHEM_EXECUTABLE"),
    ("turbomole", "ASE_WORKFLOWS_TURBOMOLE_DEFINE"),
    ("gamess_us", "ASE_WORKFLOWS_GAMESS_US_EXECUTABLE"),
])
@pytest.mark.parametrize("symbols,positions,charge,multiplicity,energy_hartree", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, 1, -1.1167593),
    ("H", [[0, 0, 0]], 0, 2, -0.4665818),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 0, 1, -74.9636308),
    ("OH2", [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], -1, 2, -74.3811367),
])
def test_installed_engines_agree_on_hf_reference(
    tmp_path, engine, env_var, symbols, positions, charge, multiplicity, energy_hartree,
):
    program = os.environ.get(env_var)
    if not program:
        pytest.skip(f"Set {env_var} to run this integration test")
    atoms = Atoms(symbols, positions=positions)
    result = run_single_point(
        atoms, tmp_path / "run",
        config(engine, program, method="UHF" if engine == "gaussian" and multiplicity > 1 else "HF",
               basis="STO-3G", charge=charge,
               multiplicity=multiplicity, nprocs=1),
    )
    assert result.energy_ev / Hartree == pytest.approx(energy_hartree, abs=1e-4)
    assert atoms.positions.tolist() == positions
    assert atoms.calc is None


@pytest.mark.parametrize("method,charge,multiplicity,energy_hartree", [
    ("PBE", 0, 1, -1.1520728),
    ("B3LYP", 0, 1, -1.1654184),
    ("PBE", 1, 2, -0.5405484),
    ("B3LYP", 1, 2, -0.5423461),
])
def test_installed_nwchem_dft_reference(tmp_path, method, charge, multiplicity, energy_hartree):
    program = os.environ.get("ASE_WORKFLOWS_NWCHEM_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_NWCHEM_EXECUTABLE to an NWChem executable")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    result = run_single_point(
        atoms, tmp_path / "run",
        config("nwchem", program, method=method, basis="STO-3G", charge=charge,
               multiplicity=multiplicity, nprocs=1),
    )
    assert result.energy_ev / Hartree == pytest.approx(energy_hartree, abs=3e-3)


@pytest.mark.parametrize("method,charge,multiplicity,energy_hartree", [
    ("PBE", 0, 1, -1.1520728), ("B3LYP", 0, 1, -1.1654184),
    ("PBE", 1, 2, -0.5405484), ("B3LYP", 1, 2, -0.5423461),
])
def test_installed_qchem_dft_reference(tmp_path, method, charge, multiplicity, energy_hartree):
    program = os.environ.get("ASE_WORKFLOWS_QCHEM_EXECUTABLE")
    if not program:
        pytest.skip("Set ASE_WORKFLOWS_QCHEM_EXECUTABLE to a licensed Q-Chem executable")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    result = run_single_point(
        atoms, tmp_path / "run",
        config("qchem", program, method=method, charge=charge, multiplicity=multiplicity, nprocs=1),
    )
    assert result.energy_ev / Hartree == pytest.approx(energy_hartree, abs=3e-3)
    assert json.loads(result.metadata.read_text())["qchem_version"]


@pytest.mark.parametrize("engine,overrides", [
    ("gaussian", {}),
    ("orca", {}),
    ("nwchem", {"nprocs": 1}),
    ("psi4", {}),
    ("pyscf", {}),
    ("xtb", {"method": "GFN2-xTB", "basis": "none"}),
    ("cp2k", {"method": "PBE", "cp2k_vacuum": 6, "cp2k_cutoff": 400, "cp2k_potential": "GTH-PBE"}),
    ("vasp", {"method": "PBE", "basis": "plane-wave", "vasp_vacuum": 6,
              "vasp_cutoff": 400, "vasp_setups": "minimal"}),
    ("gpaw", {"method": "PBE", "basis": "grid", "gpaw_vacuum": 6, "gpaw_grid_spacing": 0.2}),
    ("espresso", {"method": "PBE", "basis": "plane-wave", "espresso_vacuum": 6,
                  "espresso_ecutwfc": 50, "espresso_ecutrho": 400}),
    ("dftb", {"method": "SCC-DFTB", "basis": "slater-koster"}),
    ("qchem", {}),
    ("lammps", {"method": "LJ", "basis": "none", "nprocs": 1,
                "lammps_epsilon": 0.01, "lammps_sigma": 3.0, "lammps_cutoff": 8.0}),
])
@pytest.mark.parametrize("geometry_problem", ["empty", "nonfinite", "periodic", "constrained"])
def test_all_engines_reject_invalid_geometry_before_creating_output(
    tmp_path, engine, overrides, geometry_problem, fake_slakos, espresso_pseudos,
):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    if geometry_problem == "empty":
        atoms = Atoms()
    elif geometry_problem == "nonfinite":
        atoms.positions[0, 0] = float("nan")
    elif geometry_problem == "periodic":
        atoms.pbc = True
    else:
        atoms.set_constraint(FixAtoms(indices=[0]))
    if engine == "dftb":
        overrides = {**overrides, "dftb_slako_dir": fake_slakos,
                     "dftb_max_angular_momentum": {
                         symbol: "s" for symbol in set(atoms.get_chemical_symbols())
                     }}
    elif engine == "espresso":
        overrides = {**overrides, "espresso_pseudopotentials": {
            symbol: espresso_pseudos[symbol] for symbol in set(atoms.get_chemical_symbols())
        }}
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        run_single_point(atoms, output, config(engine, sys.executable, **overrides))
    assert not output.exists()


@pytest.mark.parametrize("engine,exception", [
    ("gaussian", CalculationFailed),
    ("orca", subprocess.CalledProcessError),
])
def test_engine_failure_does_not_report_success(tmp_path, molecule, engine, exception):
    program = tmp_path / "failure"
    program.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(7)\n")
    program.chmod(0o755)
    with pytest.raises(exception):
        run_single_point(molecule, tmp_path / "run", config(engine, str(program)))
    assert not (tmp_path / "run" / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"charge": 1},
    {"multiplicity": 0},
    {"nprocs": 0},
    {"method": "HF Opt"},
    {"engine": "unknown"},
])
def test_invalid_config_does_not_create_output(tmp_path, molecule, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable, **overrides))
    assert not (tmp_path / "run").exists()


def test_geometry_and_existing_output_validation(tmp_path, molecule):
    xyz = tmp_path / "many.xyz"
    xyz.write_text("1\nfirst\nH 0 0 0\n1\nsecond\nH 0 0 1\n")
    with pytest.raises(ValueError, match="exactly one"):
        read_geometry(xyz)
    molecule.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(molecule, tmp_path / "run", config("orca", sys.executable))
    molecule.pbc = False
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        run_single_point(molecule, existing, config("orca", sys.executable))


def test_cli_runs_and_reports_invalid_executable(tmp_path, capsys):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    program = executable(tmp_path, ORCA_OUTPUT)
    args = ["--geometry", str(xyz), "--output", str(tmp_path / "run"),
            "--engine", "orca", "--executable", program, "--method", "HF",
            "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1"]
    assert main(args) == 0
    assert "Energy:" in capsys.readouterr().out
    args[3] = str(tmp_path / "another")
    args[7] = str(tmp_path / "missing")
    assert main(args) == 1
    assert "Executable not found" in capsys.readouterr().err
