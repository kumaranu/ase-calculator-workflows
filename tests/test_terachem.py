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
def fake_terachem(tmp_path):
    executable = tmp_path / "fake terachem"
    executable.write_text(f"#!{sys.executable}\n" + """\
import json
import os
from pathlib import Path
import re
import sys
from ase.io import read

mode = os.environ.get("FAKE_TC_MODE", "")
Path("record.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(3)
inp = Path("terachem.in").read_text()
charge = int(re.search(r"(?m)^charge (-?\\d+)$", inp).group(1))
electrons = int(read("geometry.xyz").numbers.sum()) - charge
if mode == "wrong-electrons":
    electrons += 2
error = os.environ.get("FAKE_TC_SCF_ERROR", "0.001" if mode == "unconverged" else "0.00000010")
scf_energy = "-1.0" if mode == "mismatch" else "-1.11675930"
energy = "nan" if mode == "nan" else "-1.11675930"
lines = [
    "* TeraChem v1.9 *" if mode != "missing-version" else "TeraChem",
    "Method: Hartree-Fock",
    "Wavefunction: RESTRICTED",
    "Basis set: sto-3g" if mode != "basis" else "Basis set: 6-31g",
    f"Total charge: {charge}",
    f"Total electrons: {electrons} ({electrons // 2}-alpha, {electrons // 2}-beta)",
    "Number electrons modeled by ECPs: 0",
    "Iter DIIS Error Energy change Energy Time(s)",
    "1 0.1 -1.0 -1.0 0.1",
    f"2 {error} -0.11675930 {scf_energy} 0.1",
    f"FINAL ENERGY: {energy} a.u.",
]
if mode == "duplicate":
    lines.append(f"FINAL ENERGY: {energy} a.u.")
if mode != "missing-termination":
    lines.append("Job finished: test")
print("\\n".join(lines))
""")
    executable.chmod(0o755)
    return str(executable)


def config(executable, **overrides):
    values = dict(engine="terachem", method="HF", basis="STO-3G", charge=0,
                  multiplicity=1, executable=executable)
    values.update(overrides)
    return SinglePointConfig(**values)


def molecule():
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.741234567891]])


@pytest.mark.parametrize("charge", [0, -2])
def test_terachem_single_point(tmp_path, fake_terachem, monkeypatch, charge):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    atoms = molecule()
    atoms.info["charge"] = 42
    atoms.set_initial_charges([1, 2])
    result = run_single_point(atoms, tmp_path / "output with spaces", config(fake_terachem, charge=charge))
    inp = (result.output_dir / "terachem.in").read_text()
    assert f"charge {charge}\n" in inp
    for entry in ("coordinates geometry.xyz", "units angstrom", "spinmult 1", "method rhf",
                  "basis sto-3g", "run energy", "gpus 1", "precision double", "convthre 1.0e-6"):
        assert entry in inp
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(atoms.positions, abs=1e-14)
    record = json.loads((result.output_dir / "record.json").read_text())
    assert record == {"args": ["terachem.in"], "visible": "2", "threads": ["1"] * 3}
    assert result.energy_ev == pytest.approx(-1.11675930 * Hartree)
    assert json.loads(result.metadata.read_text())["terachem_version"] == "1.9"
    assert atoms.info["charge"] == 42 and atoms.get_initial_charges().tolist() == [1, 2]
    assert atoms.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("wrong-electrons", "settings"), ("basis", "settings"),
    ("missing-version", "version"),
    ("missing-termination", "completed SCF"), ("duplicate", "completed SCF"),
    ("unconverged", "converged"), ("mismatch", "converged"), ("nan", "converged"),
])
def test_invalid_results_are_not_published(tmp_path, fake_terachem, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_TC_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule(), output, config(fake_terachem))
    assert (output / "terachem.log").exists()
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("error,accepted", [("0.00000100", True), ("0.00000101", False)])
def test_scf_threshold_boundary(tmp_path, fake_terachem, monkeypatch, error, accepted):
    monkeypatch.setenv("FAKE_TC_SCF_ERROR", error)
    if accepted:
        run_single_point(molecule(), tmp_path / "run", config(fake_terachem))
    else:
        with pytest.raises(RuntimeError, match="converged"):
            run_single_point(molecule(), tmp_path / "run", config(fake_terachem))


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"basis": "6-31G"}, {"charge": 1}, {"charge": 2},
    {"multiplicity": 3}, {"nprocs": 2},
])
def test_invalid_settings_rejected_before_output(tmp_path, fake_terachem, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule(), tmp_path / "run", config(fake_terachem, **overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("kind", ["periodic", "constraint", "element"])
def test_invalid_geometry(tmp_path, fake_terachem, kind):
    atoms = Atoms("Na") if kind == "element" else molecule()
    if kind == "periodic":
        atoms.pbc = True
    elif kind == "constraint":
        atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError):
        run_single_point(atoms, tmp_path / "run", config(fake_terachem))
    assert not (tmp_path / "run").exists()


def test_cli(tmp_path, fake_terachem, capsys):
    geometry = tmp_path / "h2.xyz"
    write(geometry, molecule())
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "terachem", "--executable", fake_terachem, "--method", "HF",
                 "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("ASE_WORKFLOWS_TERACHEM_EXECUTABLE"),
                    reason="Set ASE_WORKFLOWS_TERACHEM_EXECUTABLE for licensed TeraChem.")
def test_installed_terachem_h2(tmp_path):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    result = run_single_point(atoms, tmp_path / "run",
                              config(os.environ["ASE_WORKFLOWS_TERACHEM_EXECUTABLE"]))
    assert result.energy_ev / Hartree == pytest.approx(-1.1167593074, abs=1e-5)
    assert json.loads(result.metadata.read_text())["terachem_version"]
