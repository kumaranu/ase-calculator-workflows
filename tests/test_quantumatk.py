import json
import math
import os
from pathlib import Path
import sys

from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read, write
import pytest

from ase_calculator_workflows import SinglePointConfig, run_single_point
from ase_calculator_workflows.cli import main


@pytest.fixture
def fake_quantumatk(tmp_path, monkeypatch):
    (tmp_path / "ATKVersion.py").write_text("""\
import os
class Version:
    @staticmethod
    def version():
        return os.environ.get("FAKE_ATK_VERSION", "W-2024.09")
""")
    (tmp_path / "NanoLanguage.py").write_text("""\
import json
import os
from pathlib import Path
import numpy as np

class LengthUnit:
    def __rmul__(self, value):
        return np.asarray(value, dtype=float)
Angstrom = LengthUnit()
eV = "electronvolt"
Hydrogen, Carbon, Oxygen = "H", "C", "O"
class GGABasis:
    Hydrogen_DoubleZetaPolarized = "H-DZP"
    Carbon_DoubleZetaPolarized = "C-DZP"
    Oxygen_DoubleZetaPolarized = "O-DZP"
class GGA:
    PBE = "PBE"
class LCAOCalculator:
    def __init__(self, basis_set, exchange_correlation):
        self.basis = basis_set
        self.xc = exchange_correlation
        self.updated = False
    def isConverged(self):
        return self.updated and not os.environ.get("FAKE_ATK_UNCONVERGED")
class MoleculeConfiguration:
    def __init__(self, elements, cartesian_coordinates):
        self.elements = elements
        self.coordinates = cartesian_coordinates.tolist()
    def setCalculator(self, calculator):
        self.calc = calculator
    def calculator(self):
        return self.calc
    def update(self):
        if os.environ.get("FAKE_ATK_FAILED"):
            raise RuntimeError("QuantumATK failed.")
        self.calc.updated = True
def nlprint(configuration):
    Path("record.json").write_text(json.dumps({
        "elements": configuration.elements,
        "coordinates": configuration.coordinates,
        "basis": configuration.calc.basis,
        "xc": configuration.calc.xc,
        "threads": [os.environ.get(name) for name in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
    }))
class TotalEnergy:
    def __init__(self, configuration):
        if not configuration.calculator().isConverged():
            raise RuntimeError("Energy requested before convergence.")
    def evaluate(self):
        return self
    def inUnitsOf(self, unit):
        assert unit == eV
        return float(os.environ.get("FAKE_ATK_ENERGY", "-20.25"))
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


def config(**overrides):
    values = dict(engine="quantumatk", method="PBE", basis="DZP", charge=0,
                  multiplicity=1, executable=sys.executable)
    values.update(overrides)
    return SinglePointConfig(**values)


def water():
    return Atoms("OH2", positions=[[0, 0, 0], [0.765432109876, 0, 0.6],
                                   [-0.765432109876, 0, 0.6]])


@pytest.mark.parametrize("atoms", [
    water(),
    Atoms("CH4", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]]),
])
def test_quantumatk_calculation(tmp_path, fake_quantumatk, atoms):
    atoms.info["charge"] = 42
    atoms.set_initial_charges([0.1] * len(atoms))
    result = run_single_point(atoms, tmp_path / "output with spaces", config())
    record = json.loads((result.output_dir / "record.json").read_text())
    assert record["elements"] == atoms.get_chemical_symbols()
    assert record["coordinates"] == pytest.approx(atoms.positions, abs=1e-14)
    assert record["basis"] == [symbol + "-DZP" for symbol in sorted(set(atoms.get_chemical_symbols()))]
    assert record["xc"] == "PBE"
    assert record["threads"] == ["1"] * 3
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(atoms.positions, abs=1e-14)
    assert result.energy_ev == pytest.approx(-20.25)
    assert json.loads(result.metadata.read_text())["quantumatk_version"] == "W-2024.09"
    assert atoms.info["charge"] == 42 and atoms.get_initial_charges().tolist() == [0.1] * len(atoms)
    assert atoms.calc is None


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "SZ"}, {"charge": 2}, {"multiplicity": 3},
    {"nprocs": 2},
])
def test_invalid_settings_rejected(tmp_path, overrides):
    with pytest.raises(ValueError):
        run_single_point(water(), tmp_path / "run", config(**overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("kind", ["periodic", "constraint", "element", "odd"])
def test_invalid_geometry_rejected(tmp_path, kind):
    atoms = Atoms("N2") if kind == "element" else Atoms("H") if kind == "odd" else water()
    if kind == "periodic":
        atoms.pbc = True
    if kind == "constraint":
        atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError):
        run_single_point(atoms, tmp_path / "run", config())
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_ATK_FAILED", "1", "QuantumATK failed"),
    ("FAKE_ATK_UNCONVERGED", "1", "SCF did not converge"),
    ("FAKE_ATK_ENERGY", "nan", "finite energy"),
    ("FAKE_ATK_VERSION", "", "did not report its version"),
])
def test_worker_failure_is_not_published(tmp_path, fake_quantumatk, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="QuantumATK worker failed"):
        run_single_point(water(), output, config())
    assert message in (output / "quantumatk-worker.log").read_text()
    assert not (output / "metadata.json").exists()
    assert not (output / "quantumatk-result.json").exists()


@pytest.mark.parametrize("payload", [
    "", "{}", '{"energy_ev": true, "quantumatk_version": "x"}',
    '{"energy_ev": NaN, "quantumatk_version": "x"}',
    '{"energy_ev": -1, "quantumatk_version": ""}',
])
def test_invalid_result_is_not_published(tmp_path, payload):
    executable = tmp_path / "fake-launcher"
    executable.write_text(f"#!{sys.executable}\n"
                          "import pathlib, sys\n"
                          f"pathlib.Path(sys.argv[2], 'quantumatk-result.json').write_text({payload!r})\n")
    executable.chmod(0o755)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Invalid QuantumATK result"):
        run_single_point(water(), output, config(executable=str(executable)))
    assert not (output / "metadata.json").exists()


def test_cli(tmp_path, fake_quantumatk, capsys):
    geometry = tmp_path / "water.xyz"
    write(geometry, water())
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "quantumatk", "--executable", sys.executable, "--method", "PBE",
                 "--basis", "DZP", "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("ASE_WORKFLOWS_QUANTUMATK_PYTHON"),
                    reason="Set ASE_WORKFLOWS_QUANTUMATK_PYTHON for licensed QuantumATK.")
def test_licensed_quantumatk_water(tmp_path):
    result = run_single_point(
        water(), tmp_path / "run", config(executable=os.environ["ASE_WORKFLOWS_QUANTUMATK_PYTHON"])
    )
    assert math.isfinite(result.energy_ev)
    assert json.loads(result.metadata.read_text())["quantumatk_version"]
