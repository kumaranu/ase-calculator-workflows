import json
import os
from pathlib import Path
import subprocess
import sys

from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write
import pytest

from ase_calculator_workflows import SinglePointConfig, run_single_point
from ase_calculator_workflows.cli import main


@pytest.fixture
def fake_pfp(tmp_path, monkeypatch):
    root = tmp_path / "pfp_api_client"
    calculators = root / "pfp" / "calculators"
    calculators.mkdir(parents=True)
    (root / "__init__.py").write_text('__version__ = "2.6.1"\n')
    (root / "pfp" / "__init__.py").write_text("")
    (calculators / "__init__.py").write_text("")
    (root / "pfp" / "estimator.py").write_text("""\
class EstimatorCalcMode:
    PBE = "PBE"

class Estimator:
    def __init__(self, calc_mode, model_version):
        self.calc_mode = calc_mode
        self.model_version = model_version
""")
    (calculators / "ase_calculator.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes

class ASECalculator(Calculator):
    implemented_properties = ["energy"]
    def __init__(self, estimator):
        super().__init__()
        self.estimator = estimator
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_PFP_FAILURE"):
            raise RuntimeError("simulated provider failure")
        Path("matlantis-record.json").write_text(json.dumps({
            "mode": self.estimator.calc_mode, "version": self.estimator.model_version,
            "numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
            "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(), "info": atoms.info,
            "tags": atoms.get_tags().tolist(),
        }))
        self.results["energy"] = float(os.environ.get("FAKE_PFP_ENERGY", "-3.5"))
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


def config(**overrides):
    values = dict(engine="matlantis", method="PFP", basis="none", charge=0,
                  multiplicity=1, executable=sys.executable, matlantis_model_version="v8.0.0",
                  matlantis_allow_remote=True)
    values.update(overrides)
    return SinglePointConfig(**values)


def crystal():
    return Atoms("Cu", positions=[[0.123456789012345, 0.4, 0.6]],
                 cell=[[3.123456789012345, 0.1, 0], [0, 3.5, 0.2], [0, 0, 4]], pbc=True)


@pytest.mark.parametrize("periodic", [True, False])
def test_worker_geometry_and_settings(tmp_path, fake_pfp, periodic):
    atoms = crystal()
    atoms.pbc = periodic
    atoms.info["private_extra"] = "not forwarded"
    atoms.set_tags([9])
    result = run_single_point(atoms, tmp_path / "run", config())
    record = json.loads((result.output_dir / "matlantis-record.json").read_text())
    assert record["mode"] == "PBE" and record["version"] == "v8.0.0"
    assert record["numbers"] == [29]
    assert record["positions"] == pytest.approx(atoms.positions, abs=1e-15)
    assert record["cell"] == pytest.approx(atoms.cell.array, abs=1e-15)
    assert record["pbc"] == [periodic] * 3 and record["info"] == {} and record["tags"] == [0]
    assert atoms.info["private_extra"] == "not forwarded" and atoms.calc is None
    assert result.energy_ev == -3.5
    metadata = json.loads(result.metadata.read_text())
    assert metadata["matlantis_version"] == "2.6.1"
    assert metadata["matlantis_calc_mode"] == "PBE"
    assert metadata["settings"]["matlantis_model_version"] == "v8.0.0"


@pytest.mark.parametrize("overrides", [
    {"method": "PBE"}, {"basis": "sto-3g"}, {"charge": 1}, {"multiplicity": 2},
    {"matlantis_model_version": None}, {"matlantis_model_version": "latest"},
    {"matlantis_model_version": "v8.0.0/other"}, {"matlantis_allow_remote": False},
    {"matlantis_allow_remote": 1}, {"nprocs": 2},
])
def test_invalid_settings_are_rejected_before_output(tmp_path, overrides):
    with pytest.raises(ValueError):
        run_single_point(crystal(), tmp_path / "run", config(**overrides))
    assert not (tmp_path / "run").exists()


def test_geometry_and_engine_specific_settings(tmp_path):
    for pbc, cell in [([True, True, False], [3, 3, 3]), (True, [3, 3, 0])]:
        atoms = crystal()
        atoms.pbc, atoms.cell = pbc, cell
        with pytest.raises(ValueError, match="periodic"):
            run_single_point(atoms, tmp_path / "run", config())
    atoms = crystal()
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, tmp_path / "run", config())
    with pytest.raises(ValueError, match="Matlantis-specific"):
        run_single_point(Atoms("H2"), tmp_path / "run", config(engine="pyscf", method="HF"))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_PFP_ENERGY", "nan", "finite energy"),
    ("FAKE_PFP_FAILURE", "1", "simulated provider failure"),
])
def test_worker_errors_are_reported(tmp_path, fake_pfp, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Matlantis worker failed"):
        run_single_point(crystal(), output, config())
    assert message in (output / "matlantis-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_worker_rejects_missing_permission(tmp_path, fake_pfp):
    (tmp_path / "pfp_api_client/__init__.py").write_text('raise RuntimeError("SDK was imported")\n')
    (tmp_path / "matlantis-input.json").write_text(json.dumps({"matlantis_allow_remote": False}))
    worker = Path(__file__).resolve().parents[1] / "src/ase_calculator_workflows/_matlantis_worker.py"
    process = subprocess.run([sys.executable, str(worker), str(tmp_path)], text=True, capture_output=True)
    assert process.returncode != 0
    assert "remote access has not been authorized" in process.stderr
    assert "SDK was imported" not in process.stderr
    assert not (tmp_path / "matlantis-record.json").exists()


def test_cli_remote_opt_in(tmp_path, fake_pfp, capsys):
    structure = tmp_path / "crystal.extxyz"
    write(structure, crystal())
    common = ["--geometry", str(structure), "--output", str(tmp_path / "run"),
              "--engine", "matlantis", "--executable", sys.executable, "--method", "PFP",
              "--basis", "none", "--charge", "0", "--multiplicity", "1",
              "--matlantis-model-version", "v8.0.0"]
    assert main(common) == 1
    assert "explicit permission" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
    assert main(common + ["--matlantis-allow-remote"]) == 0
    assert "Energy:" in capsys.readouterr().out
