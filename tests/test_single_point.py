import json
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
