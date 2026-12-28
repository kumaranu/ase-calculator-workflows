import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.io import read, write
import pytest

from ase_calculator_workflows import SinglePointConfig, run_single_point
from ase_calculator_workflows.cli import main


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model archive.zip"
    path.write_text("checkpoint")
    return path


def mlip_config(python, model, **overrides):
    settings = dict(engine="mlip", method="ViSNet", basis="none", charge=0,
                    multiplicity=1, executable=python, mlip_model_path=str(model))
    settings.update(overrides)
    return SinglePointConfig(**settings)


def hydrogen():
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])


@pytest.mark.parametrize("overrides", [
    {"method": "MACE"}, {"basis": "STO-3G"}, {"charge": 1},
    {"multiplicity": 2}, {"mlip_model_path": "missing"},
])
def test_invalid_settings(tmp_path, model, overrides):
    with pytest.raises(ValueError):
        run_single_point(hydrogen(), tmp_path / "run", mlip_config(sys.executable, model, **overrides))
    assert not (tmp_path / "run").exists()


def test_invalid_geometry_and_checkpoint(tmp_path, model):
    output = tmp_path / "run"
    model.write_text("")
    with pytest.raises(ValueError, match="nonempty"):
        run_single_point(hydrogen(), output, mlip_config(sys.executable, model))
    model.write_text("checkpoint")
    atoms = hydrogen()
    atoms.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(atoms, output, mlip_config(sys.executable, model))
    atoms.pbc = False
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, mlip_config(sys.executable, model))
    with pytest.raises(ValueError, match="MLIP-specific"):
        run_single_point(hydrogen(), output, SinglePointConfig(
            "pyscf", "HF", "sto-3g", 0, 1, sys.executable, mlip_model_path=str(model)))
    assert not output.exists()


def test_worker_load_and_errors(tmp_path, model, monkeypatch):
    calls = {}

    class FakeCalculator(Calculator):
        implemented_properties = ["energy"]

        def __init__(self, atoms, edge_capacity_multiplier, force_field):
            super().__init__()
            calls.update(charge=atoms.info["charge"], multiplicity=atoms.info["spin_multiplicity"],
                         multiplier=edge_capacity_multiplier, force_field=force_field)

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if calls.get("change"):
                model.write_text("changed")
            self.results["energy"] = calls.get("energy", -10.0)

    visnet = object()
    force_field = object()

    def load_model(model_type, path):
        calls.update(model_type=model_type, path=path)
        return force_field

    for name in ("mlip", "mlip.models", "mlip.models.model_io", "mlip.simulation",
                 "mlip.simulation.ase", "mlip.simulation.ase.mlip_ase_calculator"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setattr(sys.modules["mlip.models"], "Visnet", visnet, raising=False)
    monkeypatch.setattr(sys.modules["mlip.models.model_io"], "load_model_from_zip", load_model, raising=False)
    monkeypatch.setattr(sys.modules["mlip.simulation.ase.mlip_ase_calculator"],
                        "MLIPForceFieldASECalculator", FakeCalculator, raising=False)
    worker_path = Path(__file__).resolve().parents[1] / "src" / "ase_calculator_workflows" / "_mlip_worker.py"
    monkeypatch.syspath_prepend(str(worker_path.parent))
    spec = importlib.util.spec_from_file_location("test_mlip_worker", worker_path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(worker, "version", lambda name: "0.2.6")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    write(tmp_path / "geometry.xyz", hydrogen())
    (tmp_path / "mlip-input.json").write_text(json.dumps({"mlip_model_path": str(model)}))
    worker.main(tmp_path)
    assert calls == dict(model_type=visnet, path=model, charge=0, multiplicity=1,
                         multiplier=1.25, force_field=force_field)
    result = json.loads((tmp_path / "mlip-result.json").read_text())
    assert result["energy_ev"] == -10 and result["model_sha256"] == digest
    (tmp_path / "mlip-result.json").unlink()
    calls["energy"] = float("nan")
    with pytest.raises(RuntimeError, match="finite energy"):
        worker.main(tmp_path)
    calls["energy"] = -10
    calls["change"] = True
    with pytest.raises(RuntimeError, match="archive changed"):
        worker.main(tmp_path)
    monkeypatch.setattr(worker, "version", lambda name: "0.2.7")
    with pytest.raises(RuntimeError, match="0.2.6 is required"):
        worker.main(tmp_path)
    assert not (tmp_path / "mlip-result.json").exists()


def test_cli_dispatch_and_geometry(tmp_path, model, monkeypatch, capsys):
    structure = tmp_path / "hydrogen.xyz"
    write(structure, hydrogen())

    def fake_run(command, **kwargs):
        output = Path(command[-1])
        settings = json.loads((output / "mlip-input.json").read_text())
        assert settings["mlip_model_path"] == str(model.resolve())
        assert read(output / "geometry.xyz") == hydrogen()
        assert kwargs["env"]["JAX_PLATFORMS"] == "cpu"
        assert kwargs["env"]["OMP_NUM_THREADS"] == "2"
        (output / "mlip-result.json").write_text(json.dumps({
            "energy_ev": -10, "ase_version": "3.30.0", "mlip_version": "0.2.6",
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        }))

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert main(["--geometry", str(structure), "--output", str(tmp_path / "run"),
                 "--engine", "mlip", "--executable", sys.executable,
                 "--method", "ViSNet", "--basis", "none", "--charge", "0",
                 "--multiplicity", "1", "--nprocs", "2", "--mlip-model-path", str(model)]) == 0
    assert "Energy:" in capsys.readouterr().out
    metadata = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert metadata["mlip_version"] == "0.2.6"
    assert metadata["mlip_model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()


def test_installed_mlip_matches_direct_calculation(tmp_path):
    python = os.environ.get("ASE_WORKFLOWS_MLIP_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_MLIP_PYTHON to an interpreter with mlip 0.2.6")
    model = tmp_path / "random-visnet.zip"
    direct = """
import json
from ase import Atoms
from mlip.data import DatasetInfo
from mlip.models import ForceField, Visnet
from mlip.models.model_io import save_model_to_zip
from mlip.simulation.ase.mlip_ase_calculator import MLIPForceFieldASECalculator
info = DatasetInfo(atomic_energies_map={1: 0.0}, graph_cutoff_angstrom=5.0)
network = Visnet(config=Visnet.Config(num_layers=1, num_channels=16, num_heads=2,
                                      num_rbf=4), dataset_info=info)
force_field = ForceField.from_mlip_network(network)
save_model_to_zip(MODEL, force_field)
atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
atoms.info.update(charge=0, spin_multiplicity=1)
atoms.calc = MLIPForceFieldASECalculator(atoms, 1.25, force_field)
print(json.dumps({"energy": float(atoms.get_potential_energy())}))
""".replace("MODEL", repr(str(model)))
    env = os.environ.copy()
    env.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True)
    assert process.returncode == 0, process.stderr
    expected = json.loads(process.stdout.splitlines()[-1])["energy"]
    atoms = hydrogen()
    result = run_single_point(atoms, tmp_path / "run", mlip_config(python, model))
    assert result.energy_ev == pytest.approx(expected, abs=1e-5)
    assert atoms.calc is None
