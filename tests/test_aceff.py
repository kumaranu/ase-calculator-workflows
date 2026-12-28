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
    path = tmp_path / "aceff model.ckpt"
    path.write_text("checkpoint")
    return path


def aceff_config(python, model, **overrides):
    settings = dict(engine="aceff", method="AceFF-2.0", basis="none", charge=0,
                    multiplicity=1, executable=python, nprocs=2, aceff_model_path=str(model))
    settings.update(overrides)
    return SinglePointConfig(**settings)


def methane():
    return Atoms("CH4", positions=[[0, 0, 0], [.63, .63, .63], [-.63, -.63, .63],
                                    [-.63, .63, -.63], [.63, -.63, -.63]])


@pytest.mark.parametrize("overrides", [
    {"method": "AceFF"}, {"basis": "STO-3G"}, {"charge": 3},
    {"multiplicity": 3}, {"aceff_device": "gpu"}, {"aceff_model_path": "missing"},
])
def test_invalid_settings(tmp_path, model, overrides):
    with pytest.raises(ValueError):
        run_single_point(methane(), tmp_path / "run", aceff_config(sys.executable, model, **overrides))
    assert not (tmp_path / "run").exists()


def test_invalid_geometry_and_checkpoint(tmp_path, model):
    output = tmp_path / "run"
    model.write_text("")
    with pytest.raises(ValueError, match="nonempty"):
        run_single_point(methane(), output, aceff_config(sys.executable, model))
    model.write_text("checkpoint")
    with pytest.raises(ValueError, match="unsupported elements"):
        run_single_point(Atoms("Na2"), output, aceff_config(sys.executable, model))
    with pytest.raises(ValueError, match="at most 30"):
        run_single_point(Atoms("H32"), output, aceff_config(sys.executable, model))
    with pytest.raises(ValueError, match="electron count"):
        run_single_point(Atoms("H"), output, aceff_config(sys.executable, model))
    atoms = methane()
    atoms.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(atoms, output, aceff_config(sys.executable, model))
    atoms.pbc = False
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, aceff_config(sys.executable, model))
    with pytest.raises(ValueError, match="AceFF-specific"):
        run_single_point(Atoms("H2"), output, SinglePointConfig(
            "pyscf", "HF", "sto-3g", 0, 1, sys.executable, aceff_device="cpu"))
    assert not output.exists()


def test_worker_reference_energy_and_errors(tmp_path, model, monkeypatch):
    calls = {}

    class FakeCalculator(Calculator):
        implemented_properties = ["energy"]

        def __init__(self, path, device, remove_ref_energy):
            super().__init__()
            calls.update(path=path, device=device, remove_ref_energy=remove_ref_energy)

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            calls["charge"] = atoms.info["charge"]
            if calls.get("change"):
                model.write_text("changed")
            self.results["energy"] = calls.get("energy", -10.0)

    monkeypatch.setitem(sys.modules, "tensornet", types.ModuleType("tensornet"))
    monkeypatch.setitem(sys.modules, "tensornet.calculators", types.SimpleNamespace(TensorNetCalculator=FakeCalculator))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        set_num_threads=lambda count: calls.update(threads=count)))
    worker_path = Path(__file__).resolve().parents[1] / "src" / "ase_calculator_workflows" / "_aceff_worker.py"
    monkeypatch.syspath_prepend(str(worker_path.parent))
    spec = importlib.util.spec_from_file_location("test_aceff_worker", worker_path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(worker, "version", lambda name: "2.0.0")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    monkeypatch.setattr(worker, "MODEL_SHA256", digest)
    write(tmp_path / "geometry.xyz", methane())
    settings = dict(aceff_model_path=str(model), aceff_device="cuda", nprocs=2, charge=1)
    (tmp_path / "aceff-input.json").write_text(json.dumps(settings))
    worker.main(tmp_path)
    assert calls == dict(path=str(model), device="cuda", remove_ref_energy=False, charge=1, threads=2)
    result = json.loads((tmp_path / "aceff-result.json").read_text())
    assert result["energy_ev"] == -10 and result["model_sha256"] == digest
    (tmp_path / "aceff-result.json").unlink()
    calls["energy"] = float("nan")
    with pytest.raises(RuntimeError, match="finite energy"):
        worker.main(tmp_path)
    calls["energy"] = -10
    calls["change"] = True
    with pytest.raises(RuntimeError, match="checkpoint changed"):
        worker.main(tmp_path)
    with pytest.raises(RuntimeError, match="official"):
        worker.main(tmp_path)
    monkeypatch.setattr(worker, "version", lambda name: "2.1.0")
    with pytest.raises(RuntimeError, match="2.0.0 is required"):
        worker.main(tmp_path)
    assert not (tmp_path / "aceff-result.json").exists()


def test_cli_dispatch_and_geometry(tmp_path, model, monkeypatch, capsys):
    structure = tmp_path / "methane.xyz"
    write(structure, methane())

    def fake_run(command, **kwargs):
        output = Path(command[-1])
        settings = json.loads((output / "aceff-input.json").read_text())
        assert settings["charge"] == 0 and settings["aceff_model_path"] == str(model.resolve())
        assert read(output / "geometry.xyz") == methane()
        assert kwargs["env"]["OMP_NUM_THREADS"] == "2"
        (output / "aceff-result.json").write_text(json.dumps({
            "energy_ev": -10, "ase_version": "3.30.0", "aceff_version": "2.0.0",
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        }))

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert main(["--geometry", str(structure), "--output", str(tmp_path / "run"),
                 "--engine", "aceff", "--executable", sys.executable,
                 "--method", "AceFF-2.0", "--basis", "none", "--charge", "0",
                 "--multiplicity", "1", "--nprocs", "2", "--aceff-model-path", str(model)]) == 0
    assert "Energy:" in capsys.readouterr().out
    metadata = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert metadata["aceff_version"] == "2.0.0"
    assert metadata["aceff_model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()


@pytest.mark.parametrize("symbols,charge", [("CH4", 0), ("NH4", 1)])
def test_installed_aceff_matches_direct_calculation(tmp_path, symbols, charge):
    python = os.environ.get("ASE_WORKFLOWS_ACEFF_PYTHON")
    model = os.environ.get("ASE_WORKFLOWS_ACEFF_MODEL")
    if not python or not model:
        pytest.skip("Set ASE_WORKFLOWS_ACEFF_PYTHON and ASE_WORKFLOWS_ACEFF_MODEL")
    atoms = methane()
    atoms.set_chemical_symbols(symbols)
    result = run_single_point(atoms, tmp_path / "run", aceff_config(python, model, charge=charge, nprocs=1))
    direct = """
import json
from ase import Atoms
from tensornet.calculators import TensorNetCalculator
import torch
torch.set_num_threads(1)
atoms = Atoms(SYMBOLS, positions=POSITIONS)
atoms.info["charge"] = CHARGE
atoms.calc = TensorNetCalculator(MODEL, device="cpu", remove_ref_energy=False)
print(json.dumps({"energy": float(atoms.get_potential_energy())}))
""".replace("SYMBOLS", repr(symbols)).replace("POSITIONS", repr(atoms.positions.tolist())).replace(
        "CHARGE", repr(charge)).replace("MODEL", repr(str(Path(model).resolve())))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([python, "-c", direct], cwd=tmp_path, env=env, text=True,
                             capture_output=True, check=True)
    assert result.energy_ev == pytest.approx(json.loads(process.stdout.splitlines()[-1])["energy"], abs=1e-5)
