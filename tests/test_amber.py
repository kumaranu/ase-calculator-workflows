import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write
from ase.units import kcal, mol
import pytest

from ase_calculator_workflows import SinglePointConfig, run_single_point
from ase_calculator_workflows.cli import main


@pytest.fixture
def fake_amber(tmp_path, monkeypatch):
    parmed = tmp_path / "parmed"
    parmed.mkdir()
    (parmed / "__init__.py").write_text("""\
import json
from .amber import AmberParm
from .topologyobjects import ExtraPoint
def load_file(path):
    data = json.loads(open(path).read())
    if data.get("other_type"):
        return object()
    top = AmberParm()
    top.box = [1] if data.get("periodic") else None
    top.atoms = [ExtraPoint() if data.get("virtual") and i == 0 else Atom()
                 for i in range(data.get("count", 2))]
    top.parm_data = {"ATOMIC_NUMBER": data.get("numbers", [11, 17])}
    return top
class Atom:
    mass = 1.0
""")
    (parmed / "amber.py").write_text("class AmberParm: pass\n")
    (parmed / "topologyobjects.py").write_text("class ExtraPoint: mass = 0\n")
    (tmp_path / "sander.py").write_text("""\
import json
import os
from pathlib import Path
class Options:
    igb = 6
    ntb = 0
    gbsa = 0
def gas_input(): return Options()
class setup:
    def __init__(self, path, positions, box, options):
        Path("amber-recorded.json").write_text(json.dumps({
            "positions": positions.tolist(), "cut": options.cut, "box": box,
            "threads": os.environ.get("OMP_NUM_THREADS")}))
    def __enter__(self): return self
    def __exit__(self, *args): pass
class Energy:
    tot = float(os.environ.get("FAKE_AMBER_ENERGY", "-5.25"))
def energy_forces():
    if os.environ.get("FAKE_AMBER_CHANGE"):
        Path(os.environ["FAKE_AMBER_CHANGE"]).write_text("modified")
    return Energy(), []
""")
    dist = tmp_path / "sander-22.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: sander\nVersion: 22.0\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def topology(tmp_path):
    path = tmp_path / "system.prmtop"
    path.write_text("{}")
    return path


def amber_config(python, topology, **overrides):
    settings = dict(engine="amber", method="AMBER", basis="none", charge=0,
                    multiplicity=1, executable=python, nprocs=1,
                    amber_topology_path=str(topology))
    settings.update(overrides)
    return SinglePointConfig(**settings)


def test_amber_single_point(tmp_path, fake_amber, topology):
    atoms = Atoms("NaCl", positions=[[0.123456789012345, 0, 0], [3, 0, 0]])
    result = run_single_point(atoms, tmp_path / "run", amber_config(sys.executable, topology))
    record = json.loads((result.output_dir / "amber-recorded.json").read_text())
    assert record["positions"] == pytest.approx(atoms.positions, abs=1e-14)
    assert record["cut"] == 1000 and record["box"] is None and record["threads"] == "1"
    assert result.energy_ev == pytest.approx(-5.25 * kcal / mol)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["amber_version"] == "22.0"
    assert metadata["amber_topology_sha256"] == hashlib.sha256(topology.read_bytes()).hexdigest()
    assert atoms.calc is None


@pytest.mark.parametrize("data,message", [
    ({"count": 3}, "particle count"), ({"virtual": True}, "virtual sites"),
    ({"periodic": True}, "nonperiodic topology"), ({"other_type": True}, "standard AMBER"),
    ({"numbers": [17, 11]}, "element order"),
])
def test_amber_topology_failures(tmp_path, fake_amber, topology, data, message):
    topology.write_text(json.dumps(data))
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="AMBER worker failed"):
        run_single_point(Atoms("NaCl"), output, amber_config(sys.executable, topology))
    assert message in (output / "amber-worker.log").read_text()
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("variable,value,message", [
    ("FAKE_AMBER_ENERGY", "nan", "finite energy"),
    ("FAKE_AMBER_CHANGE", "topology", "changed"),
])
def test_amber_worker_failures(tmp_path, fake_amber, topology, monkeypatch, variable, value, message):
    monkeypatch.setenv(variable, str(topology) if value == "topology" else value)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="AMBER worker failed"):
        run_single_point(Atoms("NaCl"), output, amber_config(sys.executable, topology))
    assert message in (output / "amber-worker.log").read_text()
    assert not (output / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 2},
    {"nprocs": 2}, {"amber_topology_path": None},
])
def test_amber_invalid_settings(tmp_path, topology, overrides):
    with pytest.raises(ValueError, match="AMBER"):
        run_single_point(Atoms("NaCl"), tmp_path / "run", amber_config(sys.executable, topology, **overrides))
    assert not (tmp_path / "run").exists()


def test_amber_invalid_geometry_and_other_engine(tmp_path, topology):
    cfg = amber_config(sys.executable, topology)
    with pytest.raises(ValueError, match="non-periodic"):
        run_single_point(Atoms("NaCl", cell=[3, 3, 3], pbc=True), tmp_path / "pbc", cfg)
    atoms = Atoms("NaCl", positions=[[0, 0, 0], [1000, 0, 0]])
    with pytest.raises(ValueError, match="cutoff"):
        run_single_point(atoms, tmp_path / "large", cfg)
    atoms = Atoms("NaCl", constraint=FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(atoms, tmp_path / "fixed", cfg)
    with pytest.raises(ValueError, match="AMBER-specific"):
        run_single_point(Atoms("He"), tmp_path / "other", amber_config(
            sys.executable, topology, engine="orca", method="HF", basis="STO-3G"))


def test_amber_cli(tmp_path, fake_amber, topology, capsys):
    geometry = tmp_path / "geometry.xyz"
    write(geometry, Atoms("NaCl", positions=[[0, 0, 0], [3, 0, 0]]))
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "amber", "--executable", sys.executable, "--method", "AMBER",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1",
                 "--amber-topology-path", str(topology)]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("ASE_WORKFLOWS_AMBER_PYTHON"),
                    reason="AMBER Python interpreter not specified")
def test_real_amber_water_pair(tmp_path):
    python = Path(os.environ["ASE_WORKFLOWS_AMBER_PYTHON"])
    tleap = python.with_name("tleap")
    sander = python.with_name("sander")
    (tmp_path / "prepare.leap").write_text("""\
source leaprc.water.tip3p
w = copy TP3
x = copy TP3
translate x { 4.0 0.0 0.0 }
system = combine { w x }
saveamberparm system pair.prmtop pair.inpcrd
quit
""")
    subprocess.run([str(tleap), "-f", "prepare.leap"], cwd=tmp_path, check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (tmp_path / "single.in").write_text("""\
single point
 &cntrl
  imin=1, maxcyc=0, ntb=0, igb=0, cut=1000.0, ntpr=1,
 /
""")
    subprocess.run([str(sander), "-O", "-i", "single.in", "-o", "single.out",
                    "-p", "pair.prmtop", "-c", "pair.inpcrd", "-r", "single.rst"],
                   cwd=tmp_path, check=True, stdout=subprocess.PIPE,
                   stderr=subprocess.STDOUT, text=True)
    text = (tmp_path / "single.out").read_text()
    energy = float(re.search(r"NSTEP\s+ENERGY.*\n\s*\d+\s+([-\d.E+]+)", text).group(1))
    atoms = Atoms("OH2OH2", positions=[[0, 0, 0], [.9572, 0, 0], [-.239988, .926627, 0],
                                       [4, 0, 0], [4.9572, 0, 0], [3.760012, .926627, 0]])
    cfg = amber_config(str(python), tmp_path / "pair.prmtop")
    result = run_single_point(atoms, tmp_path / "run", cfg)
    assert result.energy_ev == pytest.approx(energy * kcal / mol, abs=3e-7)
    atoms.positions[3:, 0] += 1
    moved = run_single_point(atoms, tmp_path / "moved", cfg)
    assert moved.energy_ev != pytest.approx(result.energy_ev, abs=1e-4)
    with pytest.raises(RuntimeError, match="AMBER worker failed"):
        run_single_point(Atoms("H2"), tmp_path / "wrong", cfg)
    assert "particle count" in (tmp_path / "wrong" / "amber-worker.log").read_text()
