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
def fake_jaguar(tmp_path):
    executable = tmp_path / "fake jaguar"
    executable.write_text(f"#!{sys.executable}\n" + """\
import json
import os
from pathlib import Path
import re
import sys
from ase.io import read

mode = os.environ.get("FAKE_JAGUAR_MODE", "")
Path("record.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "threads": [os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
}))
if mode == "failure":
    sys.exit(3)
if mode == "missing-output":
    sys.exit(0)
inp = Path("calculation.in").read_text()
charge = int(re.search(r"(?m)^molchg=(-?\\d+)$", inp).group(1))
electrons = int(read("geometry.xyz").numbers.sum()) - charge
if mode == "wrong-electrons":
    electrons += 2
energy = "nan" if mode == "nan" else "-1.11675000000"
last_energy = "-1.11000000000" if mode == "mismatch" else "-1.11675000000"
density = os.environ.get("FAKE_JAGUAR_DENSITY", "2.0E-04" if mode == "unconverged" else "2.0E-05")
change = os.environ.get("FAKE_JAGUAR_CHANGE", "1.0E-05")
lines = [
    "Jaguar version 13.3, release 113" if mode != "missing-version" else "Jaguar",
    "basis set: sto-3g" if mode != "basis" else "basis set: 6-31g",
    f"net molecular charge: {charge}",
    "multiplicity: 1",
    f"number of electrons.......... {electrons}",
    f"number of alpha electrons.... {electrons // 2}",
    f"number of beta electrons..... {electrons // 2}",
    "number of hamiltonians....... " + ("2" if mode == "unrestricted" else "1"),
    "SCF type: HF",
    "Energy (econv): 5.00E-05",
    "RMS density (dconv): 1.00E-04",
    "etot 1 N N 0 N -1.10000000000 2.0E-03 1.0E-02",
    f"etot 2 Y Y 0 N -1.11674000000 1.7E-02 {density} 2.0E-04",
    f"etot 3 N N 0 N {last_energy} {change} 0.0E+00 0.0E+00",
    f"SCFE: SCF energy: HF {energy} hartrees iterations: 3",
]
if mode == "duplicate":
    lines.append(f"SCFE: SCF energy: HF {energy} hartrees iterations: 3")
if mode == "explicit-error":
    lines.append("ERROR 7019: fatal error")
if mode != "missing-termination":
    lines.append("Job calculation completed on localhost at test")
Path("calculation.out").write_text("\\n".join(lines) + "\\n")
""")
    executable.chmod(0o755)
    return str(executable)


def config(executable, **overrides):
    values = dict(engine="jaguar", method="HF", basis="STO-3G", charge=0,
                  multiplicity=1, executable=executable)
    values.update(overrides)
    return SinglePointConfig(**values)


def molecule():
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.741234567891]])


@pytest.mark.parametrize("charge", [0, -2])
def test_jaguar_single_point(tmp_path, fake_jaguar, charge):
    atoms = molecule()
    atoms.info["charge"] = 42
    atoms.set_initial_charges([1, 2])
    result = run_single_point(atoms, tmp_path / "output with spaces", config(fake_jaguar, charge=charge))
    inp = (result.output_dir / "calculation.in").read_text()
    for entry in ("basis=sto-3g", "dftname=HF", "igeopt=0", "ifreq=0", "isymm=0",
                  f"molchg={charge}", "multip=1", "H1 0 0 0", "H2 0 0 0.741234567891"):
        assert entry in inp
    assert read(result.output_dir / "geometry.xyz").positions == pytest.approx(atoms.positions, abs=1e-14)
    record = json.loads((result.output_dir / "record.json").read_text())
    assert record == {"args": ["run", "-WAIT", "-HOST", "localhost", "-PARALLEL", "1", "calculation.in"],
                      "threads": ["1"] * 3}
    assert result.energy_ev == pytest.approx(-1.11675 * Hartree)
    assert json.loads(result.metadata.read_text())["jaguar_version"] == "13.3.113"
    assert atoms.info["charge"] == 42 and atoms.get_initial_charges().tolist() == [1, 2]
    assert atoms.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("missing-output", "produce output"), ("wrong-electrons", "settings"),
    ("unrestricted", "settings"), ("basis", "settings"), ("missing-version", "version"),
    ("missing-termination", "completed SCF"), ("duplicate", "completed SCF"),
    ("explicit-error", "completed SCF"), ("unconverged", "converged"),
    ("mismatch", "converged"), ("nan", "converged"),
])
def test_invalid_results_are_not_published(tmp_path, fake_jaguar, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_JAGUAR_MODE", mode)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=message):
        run_single_point(molecule(), output, config(fake_jaguar))
    assert (output / "jaguar-launcher.log").exists()
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("setting,value,accepted", [
    ("FAKE_JAGUAR_DENSITY", "1.0E-04", True),
    ("FAKE_JAGUAR_DENSITY", "1.1E-04", False),
    ("FAKE_JAGUAR_CHANGE", "5.0E-05", True),
    ("FAKE_JAGUAR_CHANGE", "5.1E-05", False),
])
def test_scf_threshold_boundary(tmp_path, fake_jaguar, monkeypatch, setting, value, accepted):
    monkeypatch.setenv(setting, value)
    if accepted:
        run_single_point(molecule(), tmp_path / "run", config(fake_jaguar))
    else:
        with pytest.raises(RuntimeError, match="converged"):
            run_single_point(molecule(), tmp_path / "run", config(fake_jaguar))


@pytest.mark.parametrize("overrides", [
    {"method": "B3LYP"}, {"basis": "6-31G"}, {"charge": 1}, {"charge": 2},
    {"charge": -4}, {"multiplicity": 3}, {"nprocs": 2},
])
def test_invalid_settings_rejected_before_output(tmp_path, fake_jaguar, overrides):
    with pytest.raises(ValueError):
        run_single_point(molecule(), tmp_path / "run", config(fake_jaguar, **overrides))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("kind", ["periodic", "constraint", "element"])
def test_invalid_geometry(tmp_path, fake_jaguar, kind):
    atoms = Atoms("Na") if kind == "element" else molecule()
    if kind == "periodic":
        atoms.pbc = True
    elif kind == "constraint":
        atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError):
        run_single_point(atoms, tmp_path / "run", config(fake_jaguar))
    assert not (tmp_path / "run").exists()


def test_cli(tmp_path, fake_jaguar, capsys):
    geometry = tmp_path / "h2.xyz"
    write(geometry, molecule())
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "jaguar", "--executable", fake_jaguar, "--method", "HF",
                 "--basis", "STO-3G", "--charge", "0", "--multiplicity", "1"]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("ASE_WORKFLOWS_JAGUAR_EXECUTABLE"),
                    reason="Set ASE_WORKFLOWS_JAGUAR_EXECUTABLE for licensed Jaguar.")
def test_installed_jaguar_h2(tmp_path):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    result = run_single_point(atoms, tmp_path / "run",
                              config(os.environ["ASE_WORKFLOWS_JAGUAR_EXECUTABLE"]))
    assert result.energy_ev / Hartree == pytest.approx(-1.1167593074, abs=1e-4)
    assert json.loads(result.metadata.read_text())["jaguar_version"]
