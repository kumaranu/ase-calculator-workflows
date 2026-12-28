import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.units import Hartree
import pytest

from ase_calculator_workflows import SinglePointConfig, run_single_point
from ase_calculator_workflows.cli import main


def config(**overrides):
    settings = dict(engine="ferminet", method="FermiNet", basis="none", charge=0,
                    multiplicity=1, executable=sys.executable, ferminet_iterations=2,
                    ferminet_batch_size=4, ferminet_pretrain_iterations=0)
    settings.update(overrides)
    return SinglePointConfig(**settings)


def hydrogen():
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"charge": 1}, {"multiplicity": 2},
    {"ferminet_iterations": 0}, {"ferminet_iterations": True},
    {"ferminet_batch_size": 0}, {"ferminet_pretrain_iterations": -1},
    {"ferminet_pretrain_iterations": None}, {"basis": "sto-3g"},
    {"basis": "none", "ferminet_pretrain_iterations": 1}, {"nprocs": 2},
])
def test_invalid_settings(tmp_path, overrides):
    with pytest.raises(ValueError):
        run_single_point(hydrogen(), tmp_path / "run", config(**overrides))
    assert not (tmp_path / "run").exists()


def test_invalid_geometry_and_other_engine_options(tmp_path):
    atoms = hydrogen()
    atoms.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(atoms, tmp_path / "run", config())
    atoms.pbc = False
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, tmp_path / "run", config())
    with pytest.raises(ValueError, match="FermiNet-specific"):
        run_single_point(hydrogen(), tmp_path / "run", config(engine="pyscf", method="HF"))


def test_worker_training_and_statistics(tmp_path, monkeypatch):
    calls = {}

    def default():
        return types.SimpleNamespace(
            system=types.SimpleNamespace(), optim=types.SimpleNamespace(),
            pretrain=types.SimpleNamespace(), log=types.SimpleNamespace(),
            debug=types.SimpleNamespace(),
        )

    def train(cfg):
        calls["cfg"] = cfg
        output = Path(cfg.log.save_path)
        output.mkdir(exist_ok=True)
        with (output / "train_stats.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", "energy"])
            writer.writerows(calls.get("rows", [(0, -0.5), (1, -1.0)]))

    def atom(symbol, position, units):
        return (symbol, position, units)

    package = types.ModuleType("ferminet")
    package.base_config = types.SimpleNamespace(default=default, resolve=lambda cfg: cfg)
    package.train = types.SimpleNamespace(train=train)
    utils = types.ModuleType("ferminet.utils")
    utils.system = types.SimpleNamespace(Atom=atom)
    monkeypatch.setitem(sys.modules, "ferminet", package)
    monkeypatch.setitem(sys.modules, "ferminet.utils", utils)
    path = Path(__file__).resolve().parents[1] / "src/ase_calculator_workflows/_ferminet_worker.py"
    spec = importlib.util.spec_from_file_location("test_ferminet_worker", path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(worker, "version", lambda name: "0.2")
    write(tmp_path / "geometry.xyz", hydrogen())
    settings = dict(multiplicity=1, basis="sto-3g", ferminet_batch_size=4,
                    ferminet_iterations=2, ferminet_pretrain_iterations=1)
    (tmp_path / "ferminet-input.json").write_text(json.dumps(settings))
    worker.main(tmp_path)
    cfg = calls["cfg"]
    assert cfg.system.electrons == (1, 1)
    assert cfg.system.molecule[1] == ("H", (0.0, 0.0, 0.74), "angstrom")
    assert cfg.pretrain.basis == "sto-3g" and cfg.debug.check_nan
    assert cfg.optim.optimizer == "adam"
    result = json.loads((tmp_path / "ferminet-result.json").read_text())
    assert result["energy_ev"] == pytest.approx(-Hartree)
    (tmp_path / "ferminet-result.json").unlink()
    for rows in ([(0, -1.0)], [(0, -1.0), (2, -1.0)], [(0, float("nan")), (1, -1.0)]):
        calls["rows"] = rows
        with pytest.raises(RuntimeError):
            worker.main(tmp_path)
        assert not (tmp_path / "ferminet-result.json").exists()


def test_cli_dispatch(tmp_path, monkeypatch, capsys):
    structure = tmp_path / "h2.xyz"
    write(structure, hydrogen())

    def fake_run(command, **kwargs):
        output = Path(command[-1])
        settings = json.loads((output / "ferminet-input.json").read_text())
        assert settings["ferminet_iterations"] == 2 and settings["ferminet_batch_size"] == 4
        assert read(output / "geometry.xyz") == hydrogen()
        assert kwargs["env"]["JAX_PLATFORMS"] == "cpu"
        (output / "ferminet-result.json").write_text(json.dumps({
            "energy_ev": -2, "ase_version": "3.30.0", "ferminet_version": "0.2",
        }))

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert main(["--geometry", str(structure), "--output", str(tmp_path / "run"),
                 "--engine", "ferminet", "--executable", sys.executable,
                 "--method", "FermiNet", "--basis", "none", "--charge", "0",
                 "--multiplicity", "1", "--ferminet-iterations", "2",
                 "--ferminet-batch-size", "4", "--ferminet-pretrain-iterations", "0"]) == 0
    assert "Energy:" in capsys.readouterr().out
    metadata = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert metadata["ferminet_version"] == "0.2"
    assert metadata["ferminet_estimator"] == "last_training_batch"


@pytest.mark.parametrize(("basis", "pretrain"), [("none", 0), ("sto-3g", 1)])
def test_installed_ferminet_smoke(tmp_path, basis, pretrain):
    python = os.environ.get("ASE_WORKFLOWS_FERMINET_PYTHON")
    if not python:
        pytest.skip("Set ASE_WORKFLOWS_FERMINET_PYTHON to an interpreter with FermiNet and ASE")
    result = run_single_point(hydrogen(), tmp_path / "run", config(
        executable=python, basis=basis, ferminet_pretrain_iterations=pretrain))
    with (result.output_dir / "ferminet-training/train_stats.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert result.energy_ev == pytest.approx(float(rows[-1]["energy"]) * Hartree)
