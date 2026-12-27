import json
import os
from pathlib import Path
import re
import subprocess
import sys

from ase import Atoms
from ase.calculators.calculator import CalculationFailed
from ase.units import Hartree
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
method = args[args.index("--gfn") + 1]
Path("arguments.json").write_text(json.dumps({
    "args": args,
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
    "geometry": Path("geometry.xyz").read_text(),
}))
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


@pytest.fixture
def molecule():
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])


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


def cp2k_config(program, **overrides):
    values = dict(method="PBE", basis="DZVP-MOLOPT-SR-GTH", cp2k_vacuum=6.0,
                  cp2k_cutoff=400.0, cp2k_potential="GTH-PBE")
    values.update(overrides)
    return config("cp2k", program, **values)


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


@pytest.fixture
def fake_psi4(tmp_path, monkeypatch):
    (tmp_path / "psi4.py").write_text(FAKE_PSI4)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def fake_pyscf(tmp_path, monkeypatch):
    (tmp_path / "pyscf.py").write_text(FAKE_PYSCF)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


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
    assert data["resolved_executable"] == program
    content = (result.output_dir / input_file).read_text()
    assert "HF" in content and "STO-3G" in content
    assert molecule.calc is None
    assert (result.output_dir / "geometry.xyz").exists()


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
