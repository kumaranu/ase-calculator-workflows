import hashlib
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
def fake_mattersim(tmp_path, monkeypatch):
    package = tmp_path / "mattersim"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "forcefield.py").write_text("""\
import json
import os
from pathlib import Path
from ase.calculators.calculator import Calculator, all_changes
class Potential:
    @classmethod
    def from_checkpoint(cls, path, device, load_training_state):
        obj = cls()
        obj.path, obj.device, obj.training = path, device, load_training_state
        return obj
class MatterSimCalculator(Calculator):
    implemented_properties = ["energy"]
    def __init__(self, potential, device, compute_stress):
        super().__init__()
        self.potential, self.device, self.compute_stress = potential, device, compute_stress
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if os.environ.get("FAKE_MATTERSIM_CHANGE"):
            Path(self.potential.path).write_text("changed")
        Path("mattersim-recorded.json").write_text(json.dumps({
            "path": self.potential.path, "device": self.device,
            "potential_device": self.potential.device, "training": self.potential.training,
            "stress": self.compute_stress, "positions": atoms.positions.tolist(),
            "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(), "info": atoms.info,
            "charges": atoms.get_initial_charges().tolist(), "tags": atoms.get_tags().tolist(),
            "threads": os.environ["FAKE_TORCH_THREADS"],
            "environment": [os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
        }))
        self.results["energy"] = float(os.environ.get("FAKE_MATTERSIM_ENERGY", "-5.25"))
""")
    (tmp_path / "torch.py").write_text(
        'import os\ndef set_num_threads(count): os.environ["FAKE_TORCH_THREADS"] = str(count)\n')
    dist = tmp_path / "mattersim-1.2.5.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: mattersim\nVersion: 1.2.5\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model with spaces.pth"
    path.write_text("checkpoint")
    return path


def mattersim_config(python, model, **overrides):
    settings = dict(engine="mattersim", method="MatterSim", basis="none", charge=0,
                    multiplicity=1, executable=python, nprocs=2, mattersim_model_path=str(model))
    settings.update(overrides)
    return SinglePointConfig(**settings)


def crystal():
    return Atoms("Na", positions=[[0.123456789012345, 0.4, 0.6]],
                 cell=[[3.123456789012345, 0.1, 0], [0, 3.5, 0.2], [0, 0, 4]], pbc=True)


@pytest.mark.parametrize("device", [None, "cuda"])
def test_mattersim_worker(tmp_path, fake_mattersim, model, device):
    atoms = crystal()
    atoms.info["charge"] = 99
    atoms.set_initial_charges([0.3])
    atoms.set_tags([2])
    result = run_single_point(atoms, tmp_path / "run", mattersim_config(
        sys.executable, model, mattersim_device=device))
    record = json.loads((result.output_dir / "mattersim-recorded.json").read_text())
    assert record["path"] == str(model.resolve())
    assert record["device"] == record["potential_device"] == (device or "cpu")
    assert record["training"] is False and record["stress"] is False
    assert record["positions"] == pytest.approx(atoms.positions, abs=1e-15)
    assert record["cell"] == pytest.approx(atoms.cell.array, abs=1e-15)
    assert record["pbc"] == [True] * 3 and record["info"] == {}
    assert record["charges"] == [0] and record["tags"] == [0]
    assert record["threads"] == "2" and record["environment"] == ["2"] * 3
    assert atoms.info["charge"] == 99 and atoms.get_tags().tolist() == [2] and atoms.calc is None
    assert result.energy_ev == pytest.approx(-5.25)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["mattersim_version"] == "1.2.5"
    assert metadata["mattersim_model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()


@pytest.mark.parametrize("overrides", [
    {"method": "M3GNet"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 3},
    {"mattersim_device": "gpu"}, {"mattersim_model_path": "missing"},
])
def test_invalid_settings(tmp_path, model, overrides):
    with pytest.raises(ValueError):
        run_single_point(crystal(), tmp_path / "run", mattersim_config(sys.executable, model, **overrides))
    assert not (tmp_path / "run").exists()


def test_empty_model_and_invalid_geometry(tmp_path, model):
    output = tmp_path / "run"
    model.write_text("")
    with pytest.raises(ValueError, match="nonempty"):
        run_single_point(crystal(), output, mattersim_config(sys.executable, model))
    model.write_text("checkpoint")
    for pbc, cell in [(False, [3, 3, 3]), ([True, True, False], [3, 3, 3]), (True, [3, 3, 0])]:
        atoms = crystal()
        atoms.pbc, atoms.cell = pbc, cell
        with pytest.raises(ValueError, match="fully periodic"):
            run_single_point(atoms, output, mattersim_config(sys.executable, model))
    atoms = crystal()
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, mattersim_config(sys.executable, model))
    with pytest.raises(ValueError, match="MatterSim-specific"):
        run_single_point(Atoms("H2"), output, SinglePointConfig(
            "pyscf", "HF", "sto-3g", 0, 1, sys.executable, mattersim_device="cpu"))
    assert not output.exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_MATTERSIM_ENERGY", "nan", "finite energy"),
    ("FAKE_MATTERSIM_CHANGE", "1", "checkpoint changed"),
])
def test_worker_failure(tmp_path, fake_mattersim, model, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="MatterSim worker failed"):
        run_single_point(crystal(), output, mattersim_config(sys.executable, model))
    assert message in (output / "mattersim-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_unsupported_version(tmp_path, fake_mattersim, model):
    (tmp_path / "mattersim-1.2.5.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: mattersim\nVersion: 1.2.4\n")
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="MatterSim worker failed"):
        run_single_point(crystal(), output, mattersim_config(sys.executable, model))
    assert "MatterSim 1.2.5 is required" in (output / "mattersim-worker.log").read_text()
    assert not (output / "metadata.json").exists()


def test_cli(tmp_path, fake_mattersim, model, capsys):
    structure = tmp_path / "crystal.extxyz"
    write(structure, crystal())
    assert main(["--geometry", str(structure), "--output", str(tmp_path / "run"),
                 "--engine", "mattersim", "--executable", sys.executable, "--method", "MatterSim",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1",
                 "--mattersim-model-path", str(model)]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("symbols,positions,cell", [
    ("Si2", [[0, 0, 0], [1.3575, 1.3575, 1.3575]], [5.43] * 3),
    ("Li2O", [[0, 0, 0], [2, 2, 2], [1, 1, 1]], [5] * 3),
])
def test_installed_mattersim_matches_direct_calculation(tmp_path, symbols, positions, cell):
    python = os.environ.get("ASE_WORKFLOWS_MATTERSIM_PYTHON")
    model = os.environ.get("ASE_WORKFLOWS_MATTERSIM_MODEL")
    if not python or not model:
        pytest.skip("Set ASE_WORKFLOWS_MATTERSIM_PYTHON and ASE_WORKFLOWS_MATTERSIM_MODEL")
    atoms = Atoms(symbols, positions=positions, cell=cell, pbc=True)
    result = run_single_point(atoms, tmp_path / "run", mattersim_config(python, model, nprocs=1))
    direct = """
import json
from ase import Atoms
from mattersim.forcefield import MatterSimCalculator
import torch
torch.set_num_threads(1)
atoms = Atoms(SYMBOLS, positions=POSITIONS, cell=CELL, pbc=True)
atoms.calc = MatterSimCalculator(load_path=MODEL, device="cpu", compute_stress=False,
                                 load_training_state=False)
print(json.dumps({"energy": float(atoms.get_potential_energy())}))
""".replace("SYMBOLS", repr(symbols)).replace("POSITIONS", repr(positions)).replace(
        "CELL", repr(cell)).replace("MODEL", repr(str(Path(model).resolve())))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-6)
