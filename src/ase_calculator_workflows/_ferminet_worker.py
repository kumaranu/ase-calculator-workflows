"""Train FermiNet in an isolated Python process."""

import csv
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import ase
from ase.io import read
from ase.units import Hartree
from ferminet import base_config, train
from ferminet.utils import system


def main(output: Path) -> None:
    settings = json.loads((output / "ferminet-input.json").read_text())
    atoms = read(output / "geometry.xyz", format="xyz")
    electrons = int(atoms.numbers.sum())
    unpaired = settings["multiplicity"] - 1
    cfg = base_config.default()
    cfg.system.molecule = [
        system.Atom(symbol, tuple(position), units="angstrom")
        for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions)
    ]
    cfg.system.electrons = ((electrons + unpaired) // 2, (electrons - unpaired) // 2)
    cfg.batch_size = settings["ferminet_batch_size"]
    cfg.optim.iterations = settings["ferminet_iterations"]
    cfg.optim.optimizer = "adam"
    cfg.pretrain.iterations = settings["ferminet_pretrain_iterations"]
    if cfg.pretrain.iterations:
        cfg.pretrain.basis = settings["basis"]
    cfg.log.save_path = str(output / "ferminet-training")
    cfg.log.stats_frequency = 1
    cfg.debug.check_nan = True
    train.train(base_config.resolve(cfg))

    stats_path = output / "ferminet-training" / "train_stats.csv"
    with stats_path.open(newline="") as stream:
        count = 0
        energy = math.nan
        for row in csv.DictReader(stream):
            if int(row["step"]) != count:
                raise RuntimeError("FermiNet training statistics are incomplete.")
            energy = float(row["energy"])
            if not math.isfinite(energy):
                raise RuntimeError("FermiNet did not return a finite energy.")
            count += 1
    if count != cfg.optim.iterations:
        raise RuntimeError("FermiNet training statistics are incomplete.")
    (output / "ferminet-result.json").write_text(json.dumps({
        "energy_ev": energy * Hartree,
        "ase_version": ase.__version__,
        "ferminet_version": version("ferminet"),
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
