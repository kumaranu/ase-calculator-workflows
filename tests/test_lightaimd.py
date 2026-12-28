import hashlib
import json
import os
from pathlib import Path
import sys

from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.units import Hartree
import pytest

from ase_calculator_workflows import SinglePointConfig, run_single_point
from ase_calculator_workflows.cli import main


@pytest.fixture
def basis(tmp_path):
    def shell(angular):
        return {"function_type": "gto", "angular_momentum": angular,
                "exponents": ["1.0", "0.5", "0.1"],
                "coefficients": [["0.1", "0.2", "0.3"] for _ in angular]}

    data = {"name": "STO-3G", "elements": {
        "1": {"electron_shells": [shell([0])]},
        "8": {"electron_shells": [shell([0]), shell([0, 1])]},
    }}
    path = tmp_path / "basis.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def program(tmp_path):
    path = tmp_path / "lightaimd"
    path.write_text(f"""#!{sys.executable}
import os
from pathlib import Path
import sys
assert sys.argv[1:] == ["--hf", "--mol", "geometry.xyz", "--basis-set", "lightaimd-basis.json",
                        "--diis-subspace-size", "1"]
assert os.environ["OMP_NUM_THREADS"] == "1"
mode = os.environ.get("FAKE_LIGHTAIMD", "ok")
if mode == "fail":
    sys.exit(1)
if mode == "basis-change":
    Path("lightaimd-basis.json").write_text("changed")
print("Starting HF SCF loop")
print("[12:00:00] Step  0: energy: -1.0000000000000e+00, energy_diff: 1.000000000000e+00, rmsd: 1.000000000000e+00")
if mode == "nan":
    print("[12:00:01] Step  1: energy: nan, energy_diff: 1.000000000000e-13, rmsd: 2.000000000000e-13")
else:
    delta = "1.000000000000e-02" if mode == "bad-delta" else "1.000000000000e-13"
    print(f"[12:00:01] Step  1: energy: -1.1167593070000e+00, energy_diff: {{delta}}, rmsd: 2.000000000000e-13")
if mode != "unconverged":
    print("Converged.")
if mode != "incomplete":
    print("The whole program took 0.123 ms")
""")
    path.chmod(0o755)
    return path


def settings(program, basis_file, **overrides):
    values = dict(engine="lightaimd", method="HF", basis="STO-3G", charge=0,
                  multiplicity=1, executable=str(program), lightaimd_basis_path=str(basis_file))
    values.update(overrides)
    return SinglePointConfig(**values)


def h2():
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])


def test_cli_runs_and_records_snapshot(tmp_path, program, basis, capsys):
    input_geometry = tmp_path / "input.xyz"
    write(input_geometry, h2())
    output = tmp_path / "run"
    assert main(["--geometry", str(input_geometry), "--output", str(output),
                 "--engine", "lightaimd", "--executable", str(program),
                 "--method", "HF", "--basis", "STO-3G", "--charge", "0",
                 "--multiplicity", "1", "--lightaimd-basis-path", str(basis)]) == 0
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["energy_ev"] == pytest.approx(-1.116759307 * Hartree)
    assert metadata["lightaimd_basis_sha256"] == hashlib.sha256(basis.read_bytes()).hexdigest()
    assert metadata["lightaimd_executable_sha256"] == hashlib.sha256(program.read_bytes()).hexdigest()
    assert (output / "lightaimd-basis.json").read_bytes() == basis.read_bytes()
    assert (output / "geometry.xyz").read_text().splitlines()[1] == "charge 0 multiplicity 1 unit angstrom"
    assert read(output / "geometry.xyz") == h2()
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"basis": "6-31G"}, {"multiplicity": 3},
    {"nprocs": 2}, {"charge": 1}, {"charge": 2}, {"charge": -4},
    {"lightaimd_basis_path": "missing"},
])
def test_rejects_invalid_settings(tmp_path, program, basis, overrides):
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        run_single_point(h2(), output, settings(program, basis, **overrides))
    assert not output.exists()


@pytest.mark.parametrize("mutation", ["name", "missing", "ecp", "shells", "coefficients", "nonfinite", "underscore"])
def test_rejects_invalid_basis(tmp_path, program, basis, mutation):
    data = json.loads(basis.read_text())
    entry = data["elements"]["1"]
    if mutation == "name":
        data["name"] = None
    elif mutation == "missing":
        del data["elements"]["1"]
    elif mutation == "ecp":
        entry["ecp_potentials"] = [{"angular_momentum": [0]}]
    elif mutation == "shells":
        entry["electron_shells"][0]["angular_momentum"] = [1]
    elif mutation == "coefficients":
        entry["electron_shells"][0]["coefficients"] = [["1"]]
    elif mutation == "nonfinite":
        entry["electron_shells"][0]["exponents"][0] = "nan"
    else:
        entry["electron_shells"][0]["exponents"][0] = "1_0"
    basis.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="STO-3G"):
        run_single_point(h2(), tmp_path / "run", settings(program, basis))
    assert not (tmp_path / "run").exists()


def test_rejects_unsupported_geometry_and_foreign_option(tmp_path, program, basis):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="elements H through Ne"):
        run_single_point(Atoms("Na2"), output, settings(program, basis))
    atoms = h2()
    atoms.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(atoms, output, settings(program, basis))
    atoms.pbc = False
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, output, settings(program, basis))
    with pytest.raises(ValueError, match="LightAIMD-specific"):
        run_single_point(h2(), output, SinglePointConfig("pyscf", "HF", "sto-3g", 0, 1,
                                                         sys.executable, lightaimd_basis_path=str(basis)))
    assert not output.exists()


@pytest.mark.parametrize("failure", ["fail", "unconverged", "nan", "bad-delta", "incomplete", "basis-change"])
def test_rejects_failed_calculations(tmp_path, program, basis, monkeypatch, failure):
    monkeypatch.setenv("FAKE_LIGHTAIMD", failure)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="LightAIMD"):
        run_single_point(h2(), output, settings(program, basis))
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("symbols,positions,charge,expected", [
    ("H2", [[0, 0, 0], [0, 0, 0.74]], 0, -1.1167593074),
    ("OH2", [[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0]], 0, -74.9624891153),
    ("H3", [[0, 0, 0], [0, 0, 0.74], [0.64, 0, 0.37]], 1, -1.1764977307),
])
def test_installed_lightaimd_against_hf_reference(tmp_path, symbols, positions, charge, expected):
    program = os.environ.get("ASE_WORKFLOWS_LIGHTAIMD_EXECUTABLE")
    basis = os.environ.get("ASE_WORKFLOWS_LIGHTAIMD_BASIS")
    if not program or not basis:
        pytest.skip("Set ASE_WORKFLOWS_LIGHTAIMD_EXECUTABLE and ASE_WORKFLOWS_LIGHTAIMD_BASIS")
    atoms = Atoms(symbols, positions=positions)
    result = run_single_point(atoms, tmp_path / "run", settings(program, basis, charge=charge))
    assert result.energy_ev / Hartree == pytest.approx(expected, abs=1e-5)
    assert atoms.calc is None
