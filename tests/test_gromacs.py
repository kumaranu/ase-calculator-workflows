import hashlib
import json
import os
import subprocess
import sys

from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write
from ase.units import kJ, mol
import pytest

from ase_calculator_workflows import SinglePointConfig, run_single_point
from ase_calculator_workflows.cli import main


FAKE_GMX = r"""
import os
from pathlib import Path
import sys

mode = os.environ.get("FAKE_GMX_MODE", "")
command = sys.argv[1]
if mode == "failure":
    sys.exit(1)
if command == "--version":
    print("GROMACS version: 2025.4")
    print("MPI library: thread_mpi")
elif command == "dump":
    print('''
    natoms = 2
    pbc = xyz
    #posres_xA = 0
    #posres_xB = 0
    atom[0]={ptype= Atom}
    atom[1]={ptype= Atom}
    pull = false
    awh = false
    rotation = false
    interactiveMD = false
    QMMM = false
    free-energy = no
    '''.replace("natoms = 2", "natoms = 3" if mode == "count" else "natoms = 2")
       .replace("ptype= Atom", "ptype= VSite" if mode == "virtual" else "ptype= Atom")
       .replace("#posres_xA = 0", "#posres_xA = 1" if mode == "posres" else "#posres_xA = 0")
       .replace("pull = false", "pull = true" if mode == "pull" else "pull = false")
       .replace("pbc = xyz", "pbc = no" if mode == "pbc" else "pbc = xyz")
       .replace("free-energy = no", "free-energy = yes" if mode == "free-energy" else "free-energy = no"))
elif command == "mdrun":
    Path("rerun.log").write_text("" if mode == "completion" else "Finished mdrun")
elif command == "energy":
    assert sys.stdin.read() == "Potential\n0\n"
    if mode == "changed":
        Path(os.environ["FAKE_GMX_TPR"]).write_bytes(b"changed")
    data = {"multiple": "0 -1\n1 -2\n", "nan": "0 nan\n",
            "columns": "0 -1 -2\n"}.get(mode, "0 -0.930660724640\n")
    Path("potential.xvg").write_text(data)
"""


@pytest.fixture
def fake_gmx(tmp_path):
    executable = tmp_path / "fake gmx"
    executable.write_text(f"#!{sys.executable}\n" + FAKE_GMX)
    executable.chmod(0o755)
    return str(executable)


@pytest.fixture
def tpr(tmp_path):
    path = tmp_path / "system.tpr"
    path.write_bytes(b"test topology")
    return path


@pytest.fixture
def argon():
    return Atoms("Ar2", positions=[[0, 0, 0], [4, 0, 0]],
                 cell=[30, 30, 30], pbc=True)


def gromacs_config(program, tpr, **overrides):
    values = dict(engine="gromacs", method="GROMACS", basis="none", charge=0,
                  multiplicity=1, executable=program, nprocs=1,
                  gromacs_tpr_path=str(tpr))
    values.update(overrides)
    return SinglePointConfig(**values)


def test_gromacs_single_point(tmp_path, fake_gmx, tpr, argon):
    result = run_single_point(argon, tmp_path / "run with spaces", gromacs_config(fake_gmx, tpr))
    assert result.energy_ev == pytest.approx(-0.930660724640 * kJ / mol)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["gromacs_version"] == "2025.4"
    assert metadata["gromacs_tpr_sha256"] == hashlib.sha256(tpr.read_bytes()).hexdigest()
    assert (result.output_dir / "system.tpr").read_bytes() == tpr.read_bytes()
    frame = (result.output_dir / "frame.g96").read_text()
    assert "POSITIONRED\n" in frame
    assert "    0.400000000" in frame
    assert argon.positions[1, 0] == 4
    assert argon.calc is None


@pytest.mark.parametrize("mode,message", [
    ("failure", "failed"), ("count", "particle count"), ("virtual", "virtual sites"),
    ("posres", "restraints"), ("pull", "pull"), ("pbc", "periodic"), ("free-energy", "free-energy"),
    ("completion", "completion"), ("multiple", "one finite"), ("nan", "one finite"),
    ("columns", "one finite"), ("changed", "changed"),
])
def test_gromacs_failures(tmp_path, fake_gmx, tpr, argon, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_GMX_MODE", mode)
    monkeypatch.setenv("FAKE_GMX_TPR", str(tpr))
    with pytest.raises((ValueError, RuntimeError), match=message):
        run_single_point(argon, tmp_path / "run", gromacs_config(fake_gmx, tpr))
    assert not (tmp_path / "run" / "metadata.json").exists()


@pytest.mark.parametrize("overrides", [
    {"method": "HF"}, {"basis": "STO-3G"}, {"charge": 1}, {"multiplicity": 2},
    {"gromacs_tpr_path": None},
])
def test_gromacs_invalid_settings(tmp_path, fake_gmx, tpr, argon, overrides):
    with pytest.raises(ValueError):
        run_single_point(argon, tmp_path / "run", gromacs_config(fake_gmx, tpr, **overrides))
    assert not (tmp_path / "run").exists()


def test_gromacs_invalid_geometries(tmp_path, fake_gmx, tpr, argon):
    config = gromacs_config(fake_gmx, tpr)
    argon.pbc = [True, True, False]
    with pytest.raises(ValueError, match="fully periodic"):
        run_single_point(argon, tmp_path / "partial", config)
    argon.pbc = True
    argon.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        run_single_point(argon, tmp_path / "constrained", config)


def test_gromacs_options_rejected_for_other_engines(tmp_path, fake_gmx, tpr):
    with pytest.raises(ValueError, match="GROMACS-specific"):
        run_single_point(Atoms("He"), tmp_path / "run", SinglePointConfig(
            "orca", "HF", "STO-3G", 0, 1, fake_gmx, gromacs_tpr_path=str(tpr)))


def test_gromacs_cli(tmp_path, fake_gmx, tpr, argon, capsys):
    geometry = tmp_path / "atoms.json"
    write(geometry, argon)
    assert main(["--geometry", str(geometry), "--output", str(tmp_path / "run"),
                 "--engine", "gromacs", "--executable", fake_gmx, "--method", "GROMACS",
                 "--basis", "none", "--charge", "0", "--multiplicity", "1",
                 "--gromacs-tpr-path", str(tpr)]) == 0
    assert "Energy:" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("ASE_WORKFLOWS_GROMACS_EXECUTABLE"),
                    reason="GROMACS integration executable not specified")
def test_real_gromacs_argon(tmp_path):
    program = os.environ["ASE_WORKFLOWS_GROMACS_EXECUTABLE"]
    (tmp_path / "input.mdp").write_text("""\
integrator = md
nsteps = 0
cutoff-scheme = Verlet
nstlist = 1
rlist = 1.1
coulombtype = Cut-off
rcoulomb = 1.0
vdwtype = Cut-off
rvdw = 1.0
pbc = xyz
nstenergy = 0
""")
    (tmp_path / "system.top").write_text("""\
[ defaults ]
1 2 no 1.0 1.0
[ atomtypes ]
Ar 18 39.948 0.0 A 0.34 1.0
[ moleculetype ]
ARG 1
[ atoms ]
1 Ar 1 ARG Ar1 1 0.0 39.948
2 Ar 1 ARG Ar2 2 0.0 39.948
[ system ]
Argon pair
[ molecules ]
ARG 1
""")
    (tmp_path / "input.gro").write_text("""\
Argon pair
2
    1ARG    Ar1    1   0.000   0.000   0.000
    1ARG    Ar2    2   0.400   0.000   0.000
   3.00000   3.00000   3.00000
""")
    subprocess.run([program, "grompp", "-f", "input.mdp", "-p", "system.top",
                    "-c", "input.gro", "-o", "input.tpr"], cwd=tmp_path,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    tpr = tmp_path / "input.tpr"
    config = gromacs_config(program, tpr, nprocs=2)
    cell = [[32, 0, 0], [2, 31, 0], [3, 4, 32]]
    for index, distance in enumerate((4.0, 4.5, 29.0)):
        atoms = Atoms("Ar2", positions=[[0, 0, 0], [distance, 0, 0]], cell=cell, pbc=True)
        result = run_single_point(atoms, tmp_path / f"run{index}", config)
        r = min(distance, 32 - distance) / 10
        lj = lambda x: 4 * ((0.34 / x)**12 - (0.34 / x)**6)
        assert result.energy_ev == pytest.approx((lj(r) - lj(1.0)) * kJ / mol, abs=3e-7)
    wrong = Atoms("Ar", cell=cell, pbc=True)
    with pytest.raises(ValueError, match="particle count"):
        run_single_point(wrong, tmp_path / "wrong", config)
