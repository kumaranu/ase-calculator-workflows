import json
import math
import os
from pathlib import Path
import sys

from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write
from ase.units import Hartree
import pytest

from ase_calculator_workflows import SinglePointConfig, run_single_point
from ase_calculator_workflows.cli import main


@pytest.fixture
def fake_plams(tmp_path, monkeypatch):
    root = tmp_path / "scm" / "plams"
    root.mkdir(parents=True)
    (root.parent / "__init__.py").write_text("")
    (root / "__init__.py").write_text("""\
import json
import os
from pathlib import Path

class Settings:
    def __init__(self):
        self.data = {}
    def __getattr__(self, name):
        if name not in self.data:
            self.data[name] = Settings()
        return self.data[name]
    def __setattr__(self, name, value):
        if name == "data":
            object.__setattr__(self, name, value)
        else:
            self.data[name] = value
    def as_dict(self):
        return {k: v.as_dict() if isinstance(v, Settings) else v for k, v in self.data.items()}

class Atom:
    def __init__(self, symbol, coords):
        self.symbol, self.coords = symbol, coords

class Molecule:
    def __init__(self):
        self.atoms = []
        self.properties = Settings()
    def add_atom(self, atom):
        self.atoms.append(atom)

def init(path, folder):
    Path(path, folder).mkdir()

class Result:
    def ok(self):
        return not os.environ.get("FAKE_ADF_FAILED")
    def readrkf(self, section, variable, file="ams"):
        if variable == "termination status":
            return os.environ.get("FAKE_ADF_" + file.upper() + "_STATUS", "NORMAL TERMINATION")
        if variable == "release" and file == "engine":
            return os.environ.get("FAKE_ADF_VERSION", "ADF 2025")
        raise KeyError((section, variable, file))
    def get_energy(self):
        return float(os.environ.get("FAKE_ADF_ENERGY", "-0.5"))

class AMSJob:
    def __init__(self, name, molecule, settings):
        self.name, self.molecule, self.settings = name, molecule, settings
    def run(self):
        Path("adf-record.json").write_text(json.dumps({
            "name": self.name, "settings": self.settings.as_dict(),
            "charge": self.molecule.properties.charge,
            "atoms": [[a.symbol, list(a.coords)] for a in self.molecule.atoms],
        }))
        return Result()
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


def config(**overrides):
    values = dict(engine="adf", method="PBE", basis="TZP", charge=0,
                  multiplicity=1, executable=sys.executable)
    values.update(overrides)
    return SinglePointConfig(**values)


def water():
    return Atoms("OH2", positions=[[0, 0, 0], [0.765432109876, 0, 0.6],
                                   [-0.765432109876, 0, 0.6]])


@pytest.mark.parametrize("charge", [0, 2, -2])
def test_adf_settings_geometry_and_energy(tmp_path, fake_plams, charge):
    atoms = water()
    atoms.info["charge"] = 12
    atoms.set_initial_charges([1, 2, 3])
    result = run_single_point(atoms, tmp_path / "run", config(charge=charge, nprocs=2))
    record = json.loads((result.output_dir / "adf-record.json").read_text())
    settings = record["settings"]
    assert record["charge"] == charge
    assert [a[0] for a in record["atoms"]] == ["O", "H", "H"]
    assert [a[1] for a in record["atoms"]] == pytest.approx(atoms.positions, abs=1e-14)
    assert settings["input"]["ams"]["Task"] == "SinglePoint"
    assert settings["input"]["adf"] == {
        "XC": {"GGA": "PBE"}, "Basis": {"Type": "TZP", "Core": "None"},
        "Relativity": {"Level": "Scalar", "Formalism": "ZORA"},
        "SCF": {"Converge": "1e-6 1e-6"},
    }
    assert settings["runscript"]["nproc"] == 2
    assert result.energy_ev == pytest.approx(-0.5 * Hartree)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["adf_version"] == "ADF 2025"
    assert metadata["adf_energy_reference"] == "neutral_spherical_atomic_fragments"
    assert atoms.info["charge"] == 12 and atoms.get_initial_charges().tolist() == [1, 2, 3]
    assert atoms.calc is None


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"basis": "DZP"}, {"multiplicity": 3},
    {"charge": 1}, {"charge": 10}, {"nprocs": 0},
])
def test_invalid_settings_rejected_before_output(tmp_path, overrides):
    with pytest.raises(ValueError):
        run_single_point(water(), tmp_path / "run", config(**overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("constraint", [False, True])
def test_periodic_or_constrained_geometry_rejected(tmp_path, constraint):
    atoms = water()
    if constraint:
        atoms.set_constraint(FixAtoms(indices=[0]))
    else:
        atoms.pbc = True
    with pytest.raises(ValueError, match="non-periodic, unconstrained"):
        run_single_point(atoms, tmp_path / "run", config())
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_ADF_FAILED", "1", "did not finish successfully"),
    ("FAKE_ADF_AMS_STATUS", "NORMAL TERMINATION with warnings", "without warnings"),
    ("FAKE_ADF_ENGINE_STATUS", "NORMAL TERMINATION with warnings", "without warnings"),
    ("FAKE_ADF_ENGINE_STATUS", "ERROR", "without warnings"),
    ("FAKE_ADF_VERSION", "", "did not report its version"),
    ("FAKE_ADF_ENERGY", "nan", "finite energy"),
])
def test_failed_results_not_published(tmp_path, fake_plams, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="ADF worker failed"):
        run_single_point(water(), output, config())
    assert message in (output / "adf-worker.log").read_text()
    assert not (output / "metadata.json").exists()
    assert not (output / "adf-result.json").exists()


def test_cli_labels_energy_reference(tmp_path, fake_plams, capsys):
    geometry = tmp_path / "water.xyz"
    write(geometry, water())
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "adf", "--executable", sys.executable, "--method", "PBE",
                 "--basis", "TZP", "--charge", "0", "--multiplicity", "1"]) == 0
    assert "ADF fragment-referenced energy:" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("ASE_WORKFLOWS_ADF_PYTHON"),
                    reason="Set ASE_WORKFLOWS_ADF_PYTHON for a licensed AMS installation.")
def test_licensed_adf_water(tmp_path):
    result = run_single_point(water(), tmp_path / "run",
                              config(executable=os.environ["ASE_WORKFLOWS_ADF_PYTHON"]))
    assert math.isfinite(result.energy_ev)
    assert -50 < result.energy_ev < 0
