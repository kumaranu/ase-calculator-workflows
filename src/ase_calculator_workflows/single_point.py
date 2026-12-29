"""Run single-point calculations with ASE geometries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import TypedDict
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
from ase import Atoms
from ase.calculators.gaussian import Gaussian
from ase.calculators.nwchem import NWChem
from ase.calculators.orca import ORCA, OrcaProfile
from ase.calculators.turbomole.parameters import TurbomoleParameters
from ase.io import read, write
from ase.io.aims import write_control
from ase.units import Bohr, Hartree, Rydberg, kcal, mol

from ._gromacs import run_gromacs
from ._jaguar import run_jaguar
from ._lightaimd import read_basis as read_lightaimd_basis, run_lightaimd
from ._quantumatk import run_quantumatk
from ._terachem import run_terachem


_XTB_METHODS = {"gfn0-xtb": 0, "gfn1-xtb": 1, "gfn2-xtb": 2}
_GAMESS_BASES = {
    "sto-3g": {"gbasis": "STO", "ngauss": 3},
    "3-21g": {"gbasis": "N21", "ngauss": 3},
    "6-31g": {"gbasis": "N31", "ngauss": 6},
}


@dataclass(frozen=True)
class SinglePointConfig:
    engine: str
    method: str
    basis: str
    charge: int
    multiplicity: int
    executable: str
    nprocs: int = 1
    cp2k_vacuum: float | None = None
    cp2k_cutoff: float | None = None
    cp2k_potential: str | None = None
    vasp_vacuum: float | None = None
    vasp_cutoff: float | None = None
    vasp_setups: str | None = None
    gpaw_vacuum: float | None = None
    gpaw_grid_spacing: float | None = None
    espresso_vacuum: float | None = None
    espresso_ecutwfc: float | None = None
    espresso_ecutrho: float | None = None
    espresso_pseudopotentials: dict[str, str] | None = None
    dftb_slako_dir: str | None = None
    dftb_max_angular_momentum: dict[str, str] | None = None
    lammps_epsilon: float | None = None
    lammps_sigma: float | None = None
    lammps_cutoff: float | None = None
    abinit_vacuum: float | None = None
    abinit_cutoff: float | None = None
    abinit_pseudopotentials: dict[str, str] | None = None
    aims_species_dir: str | None = None
    castep_vacuum: float | None = None
    castep_cutoff: float | None = None
    cfour_genbas: str | None = None
    siesta_vacuum: float | None = None
    siesta_mesh_cutoff: float | None = None
    siesta_pseudopotentials: dict[str, str] | None = None
    mace_model_path: str | None = None
    mace_device: str | None = None
    torchani_device: str | None = None
    chgnet_device: str | None = None
    openmm_system_path: str | None = None
    openmm_platform: str | None = None
    uma_model_path: str | None = None
    uma_task: str | None = None
    uma_device: str | None = None
    dftd4_python: str | None = None
    matgl_model_dir: str | None = None
    matgl_device: str | None = None
    mattersim_model_path: str | None = None
    mattersim_device: str | None = None
    orb_model_path: str | None = None
    orb_device: str | None = None
    nequip_model_path: str | None = None
    nequip_device: str | None = None
    nequip_energy_units_to_ev: float | None = None
    nequip_length_units_to_angstrom: float | None = None
    nequip_species_map: dict[str, str] | None = None
    deepmd_model_path: str | None = None
    aimnet2_model_path: str | None = None
    aimnet2_device: str | None = None
    aceff_model_path: str | None = None
    aceff_device: str | None = None
    gromacs_tpr_path: str | None = None
    amber_topology_path: str | None = None
    mlip_model_path: str | None = None
    lightaimd_basis_path: str | None = None
    ferminet_iterations: int | None = None
    ferminet_batch_size: int | None = None
    ferminet_pretrain_iterations: int | None = None
    matlantis_model_version: str | None = None
    matlantis_allow_remote: bool = False


@dataclass(frozen=True)
class SinglePointResult:
    energy_ev: float
    output_dir: Path
    metadata: Path


class _PythonEngineResult(TypedDict):
    energy_ev: float
    ase_version: str
    engine_version: str
    model_sha256: str | None


class _VaspResult(TypedDict):
    energy_ev: float
    vasp_version: str
    valence_electrons: int
    pseudopotentials: list[str]


def read_geometry(path: str | Path) -> Atoms:
    """Read exactly one geometry in an ASE-supported format."""
    images = read(str(path), index=":")
    if len(images) != 1:
        raise ValueError("The input must contain exactly one geometry.")
    return images[0]


def _validate_positive_setting(config: SinglePointConfig, name: str) -> None:
    value = getattr(config, name)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or value <= 0 or value > sys.float_info.max or not math.isfinite(value)):
        raise ValueError(f"{name} must be a positive finite number.")


def _siesta_valence_electrons(atoms: Atoms, pseudos: dict[str, str]) -> int:
    symbols = atoms.get_chemical_symbols()
    if set(pseudos) != set(symbols):
        raise ValueError("SIESTA requires exactly one PSML pseudopotential per element.")
    valences = {}
    for symbol in set(symbols):
        path = pseudos[symbol]
        if not isinstance(path, str) or not path.lower().endswith(".psml"):
            raise ValueError(f"SIESTA requires a PSML pseudopotential for {symbol}.")
        try:
            root = ElementTree.parse(path).getroot()
            if root.tag.split("}")[-1] != "psml":
                raise ValueError("Expected a PSML document.")
            headers = root.findall(".//{*}pseudo-atom-spec")
            if len(headers) != 1:
                raise ValueError("Expected one pseudo-atom-spec element.")
            header = headers[0]
            atomic_number = int(header.attrib["atomic-number"])
            valence = float(header.attrib["z-pseudo"])
            label = header.attrib["atomic-label"]
        except (OSError, ElementTree.ParseError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid SIESTA PSML pseudopotential for {symbol}: {path}") from exc
        if (label.lower() != symbol.lower() or atomic_number != int(atoms.numbers[symbols.index(symbol)])
                or not math.isfinite(valence) or valence <= 0 or not valence.is_integer()
                or valence > atomic_number):
            raise ValueError(f"Invalid SIESTA PSML element or valence for {symbol}: {path}")
        valences[symbol] = int(valence)
    electrons = sum(valences[symbol] for symbol in symbols)
    if electrons % 2:
        raise ValueError("SIESTA requires an even valence electron count for a singlet.")
    return electrons


def _validate(atoms: Atoms, config: SinglePointConfig) -> Path:
    if config.engine not in ("gaussian", "orca", "nwchem", "psi4", "pyscf", "xtb", "cp2k", "vasp", "gpaw", "espresso", "dftb", "qchem", "lammps", "turbomole", "gamess_us", "abinit", "aims", "castep", "mopac", "openmolcas", "dalton", "cfour", "siesta", "adf", "terachem", "jaguar", "quantumatk", "mace_off", "torchani", "mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd", "aimnet2", "aceff", "mlip", "lightaimd", "ferminet", "molpro", "gromacs", "amber"):
        raise ValueError("Unsupported engine; choose gaussian, orca, nwchem, psi4, pyscf, xtb, cp2k, vasp, gpaw, espresso, dftb, qchem, lammps, turbomole, gamess_us, abinit, aims, castep, mopac, openmolcas, dalton, cfour, siesta, adf, terachem, jaguar, quantumatk, mace_off, torchani, mace_mp, chgnet, openmm, uma, matgl, mattersim, matlantis, orb, nequip, deepmd, aimnet2, aceff, mlip, lightaimd, ferminet, molpro, gromacs, or amber.")
    for name in ("method", "basis"):
        value = getattr(config, name)
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9+*(),._-]*", value):
            raise ValueError(f"{name} must be a single method or basis-set token.")
    for name in ("charge", "multiplicity", "nprocs"):
        if type(getattr(config, name)) is not int:
            raise ValueError(f"{name} must be an integer.")
    if config.multiplicity < 1 or config.nprocs < 1:
        raise ValueError("Multiplicity and nprocs must be positive.")
    if config.engine == "adf":
        if config.method.upper() != "PBE" or config.basis.upper() != "TZP" or config.multiplicity != 1:
            raise ValueError("ADF requires PBE, TZP, and multiplicity 1.")
        if int(atoms.numbers.sum()) - config.charge < 2:
            raise ValueError("ADF requires a positive even electron count.")
    if config.engine == "terachem":
        if (config.method.upper() != "HF" or config.basis.upper() != "STO-3G"
                or config.multiplicity != 1 or config.nprocs != 1):
            raise ValueError("TeraChem requires HF, STO-3G, multiplicity 1, and nprocs=1.")
        if int(atoms.numbers.sum()) - config.charge < 2:
            raise ValueError("TeraChem requires a positive even electron count.")
        if np.any(atoms.numbers > 10):
            raise ValueError("TeraChem currently supports elements H through Ne.")
    if config.engine == "jaguar":
        if (config.method.upper() != "HF" or config.basis.upper() != "STO-3G"
                or config.multiplicity != 1 or config.nprocs != 1):
            raise ValueError("Jaguar requires HF, STO-3G, multiplicity 1, and nprocs=1.")
        electrons = int(atoms.numbers.sum()) - config.charge
        orbitals = sum(1 if number <= 2 else 5 for number in atoms.numbers)
        if electrons < 2 or electrons % 2 or electrons > 2 * orbitals:
            raise ValueError("Jaguar requires a positive even electron count within the basis capacity.")
        if np.any(atoms.numbers > 10):
            raise ValueError("Jaguar currently supports elements H through Ne.")
    if config.engine == "quantumatk":
        if (config.method.upper() != "PBE" or config.basis.upper() != "DZP"
                or config.charge != 0 or config.multiplicity != 1 or config.nprocs != 1):
            raise ValueError("QuantumATK requires PBE, DZP, charge 0, multiplicity 1, and nprocs=1.")
        if not len(atoms) or any(symbol not in ("H", "C", "O") for symbol in atoms.get_chemical_symbols()):
            raise ValueError("QuantumATK currently supports elements H, C, and O.")
        if int(atoms.numbers.sum()) % 2:
            raise ValueError("QuantumATK requires an even electron count.")
    if config.dftd4_python is not None:
        if config.engine not in ("gaussian", "orca", "nwchem", "psi4", "pyscf"):
            raise ValueError("DFT-D4 is supported only with Gaussian, ORCA, NWChem, Psi4, or PySCF.")
        if config.method.upper() not in ("HF", "PBE", "B3LYP"):
            raise ValueError("DFT-D4 requires an uncorrected HF, PBE, or B3LYP base method.")
        if not isinstance(config.dftd4_python, str) or not shutil.which(config.dftd4_python):
            raise FileNotFoundError(f"DFT-D4 Python interpreter not found or not executable: {config.dftd4_python}")
    if type(config.matlantis_allow_remote) is not bool:
        raise ValueError("matlantis_allow_remote must be a boolean.")
    if config.engine == "matlantis":
        if config.method.upper() != "PFP" or config.basis.lower() != "none":
            raise ValueError("Matlantis requires method PFP and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("Matlantis requires charge 0 and multiplicity 1 as placeholders.")
        if config.nprocs != 1:
            raise ValueError("Matlantis requires nprocs=1 as a placeholder.")
        if not isinstance(config.matlantis_model_version, str) or not re.fullmatch(
            r"v[0-9]+\.[0-9]+\.[0-9]+", config.matlantis_model_version
        ):
            raise ValueError("Matlantis requires an explicit model version such as v8.0.0.")
        if not config.matlantis_allow_remote:
            raise ValueError("Matlantis requires explicit permission to send geometry to the remote service.")
    elif config.matlantis_model_version is not None or config.matlantis_allow_remote:
        raise ValueError("Matlantis-specific options can only be used with the Matlantis engine.")
    ferminet_options = (config.ferminet_iterations, config.ferminet_batch_size,
                        config.ferminet_pretrain_iterations)
    if config.engine == "ferminet":
        if config.method.lower() != "ferminet" or config.charge != 0:
            raise ValueError("FermiNet requires method FermiNet and charge 0.")
        if any(type(value) is not int or value < 1 for value in ferminet_options[:2]):
            raise ValueError("FermiNet requires positive integer iterations and batch size.")
        if type(config.ferminet_pretrain_iterations) is not int or config.ferminet_pretrain_iterations < 0:
            raise ValueError("FermiNet requires a nonnegative integer pretraining iteration count.")
        if (config.ferminet_pretrain_iterations == 0) != (config.basis.lower() == "none"):
            raise ValueError("FermiNet requires basis none without pretraining and a basis for HF pretraining.")
        if config.nprocs != 1:
            raise ValueError("FermiNet requires nprocs=1 as a placeholder; JAX threads are not limited by this option.")
        if not len(atoms) or np.any(atoms.numbers < 1) or np.any(atoms.numbers > 36):
            raise ValueError("FermiNet currently supports elements H through Kr.")
    elif any(value is not None for value in ferminet_options):
        raise ValueError("FermiNet-specific options can only be used with the FermiNet engine.")
    if config.engine == "lightaimd":
        if config.method.upper() != "HF" or config.basis.lower() != "sto-3g" or config.multiplicity != 1:
            raise ValueError("LightAIMD requires HF, STO-3G, and multiplicity 1.")
        if config.nprocs != 1:
            raise ValueError("LightAIMD requires nprocs=1 as a placeholder; its thread pool is not configurable.")
        if not len(atoms) or np.any(atoms.numbers < 1) or np.any(atoms.numbers > 10):
            raise ValueError("LightAIMD currently supports elements H through Ne.")
        electrons = int(atoms.numbers.sum()) - config.charge
        orbitals = sum(1 if number <= 2 else 5 for number in atoms.numbers)
        if electrons < 2 or electrons % 2 or electrons > 2 * orbitals:
            raise ValueError("LightAIMD requires a positive even electron count within the basis capacity.")
        if not isinstance(config.lightaimd_basis_path, str):
            raise ValueError("LightAIMD requires a local STO-3G BSE JSON basis file.")
        read_lightaimd_basis(atoms, config.lightaimd_basis_path)
    elif config.lightaimd_basis_path is not None:
        raise ValueError("LightAIMD-specific options can only be used with the LightAIMD engine.")
    if config.engine == "mlip":
        if config.method.lower() != "visnet" or config.basis.lower() != "none":
            raise ValueError("MLIP requires method ViSNet and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("MLIP currently requires charge 0 and multiplicity 1.")
        if not isinstance(config.mlip_model_path, str) or not Path(config.mlip_model_path).is_file():
            raise ValueError("MLIP requires a local ViSNet model archive.")
        try:
            with Path(config.mlip_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError("MLIP requires a nonempty model archive.")
        except OSError as exc:
            raise ValueError("MLIP requires a readable model archive.") from exc
    elif config.mlip_model_path is not None:
        raise ValueError("MLIP-specific options can only be used with the MLIP engine.")
    if config.engine == "aceff":
        if config.method.upper() != "ACEFF-2.0" or config.basis.lower() != "none":
            raise ValueError("AceFF requires method AceFF-2.0 and basis none.")
        if config.multiplicity != 1 or config.charge not in (-2, -1, 0, 1, 2):
            raise ValueError("AceFF-2.0 requires multiplicity 1 and charge between -2 and 2.")
        if config.aceff_device not in (None, "cpu", "cuda"):
            raise ValueError("aceff_device must be cpu or cuda.")
        if not isinstance(config.aceff_model_path, str) or not Path(config.aceff_model_path).is_file():
            raise ValueError("AceFF requires a local checkpoint file.")
        try:
            with Path(config.aceff_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError("AceFF requires a nonempty checkpoint file.")
        except OSError as exc:
            raise ValueError("AceFF requires a readable checkpoint file.") from exc
        if len(atoms) > 30:
            raise ValueError("AceFF-2.0 currently supports at most 30 atoms.")
        if not set(atoms.get_chemical_symbols()).issubset(
            {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
        ):
            raise ValueError("AceFF-2.0 geometry contains unsupported elements.")
    elif config.aceff_model_path is not None or config.aceff_device is not None:
        raise ValueError("AceFF-specific options can only be used with the AceFF engine.")
    if config.engine == "aimnet2":
        if config.method.upper() != "AIMNET2" or config.basis.lower() != "none":
            raise ValueError("AIMNet2 requires method AIMNet2 and basis none.")
        if config.multiplicity != 1:
            raise ValueError("AIMNet2 requires multiplicity 1; the standard model is closed-shell.")
        if abs(config.charge) > 2**24:
            raise ValueError("AIMNet2 charge must be exactly representable in float32.")
        if config.aimnet2_device not in (None, "cpu", "cuda"):
            raise ValueError("aimnet2_device must be cpu or cuda.")
        if not isinstance(config.aimnet2_model_path, str) or not Path(config.aimnet2_model_path).is_file():
            raise ValueError("AIMNet2 requires a local model file.")
        if Path(config.aimnet2_model_path).suffix.lower() != ".pt":
            raise ValueError("AIMNet2 requires a .pt model file.")
        try:
            with Path(config.aimnet2_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError("AIMNet2 requires a nonempty model file.")
        except OSError as exc:
            raise ValueError("AIMNet2 requires a readable model file.") from exc
        if not set(atoms.get_chemical_symbols()).issubset(
            {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"}
        ):
            raise ValueError("AIMNet2 geometry contains unsupported elements.")
    elif config.aimnet2_model_path is not None or config.aimnet2_device is not None:
        raise ValueError("AIMNet2-specific options can only be used with the AIMNet2 engine.")
    if config.engine == "deepmd":
        if config.method.upper() != "DEEPMD" or config.basis.lower() != "none":
            raise ValueError("DeePMD-kit requires method DeePMD and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("DeePMD-kit requires charge 0 and multiplicity 1 as placeholders.")
        if not isinstance(config.deepmd_model_path, str) or not Path(config.deepmd_model_path).is_file():
            raise ValueError("DeePMD-kit requires a local model file.")
        if Path(config.deepmd_model_path).suffix.lower() not in (".pb", ".pth", ".pt2", ".pte"):
            raise ValueError("DeePMD-kit requires a frozen single-file .pb, .pth, .pt2, or .pte model.")
        try:
            with Path(config.deepmd_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError("DeePMD-kit requires a nonempty model file.")
        except OSError as exc:
            raise ValueError("DeePMD-kit requires a readable model file.") from exc
    elif config.deepmd_model_path is not None:
        raise ValueError("DeePMD-kit-specific options can only be used with the DeePMD-kit engine.")
    nequip_options = (config.nequip_model_path, config.nequip_device,
                      config.nequip_energy_units_to_ev, config.nequip_length_units_to_angstrom,
                      config.nequip_species_map)
    if config.engine == "nequip":
        if config.method.upper() != "NEQUIP" or config.basis.lower() != "none":
            raise ValueError("NequIP requires method NequIP and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("NequIP requires charge 0 and multiplicity 1 as placeholders.")
        if config.nequip_device not in (None, "cpu", "cuda"):
            raise ValueError("nequip_device must be cpu or cuda.")
        if not isinstance(config.nequip_model_path, str) or not Path(config.nequip_model_path).is_file():
            raise ValueError("NequIP requires a local compiled model file.")
        try:
            with Path(config.nequip_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError("NequIP requires a nonempty compiled model file.")
        except OSError as exc:
            raise ValueError("NequIP requires a readable compiled model file.") from exc
        for name in ("nequip_energy_units_to_ev", "nequip_length_units_to_angstrom"):
            _validate_positive_setting(config, name)
        mapping = config.nequip_species_map
        if mapping is not None and (
            not isinstance(mapping, dict) or set(mapping) != set(atoms.get_chemical_symbols())
            or any(not isinstance(value, str) or not value.strip() for value in mapping.values())
        ):
            raise ValueError("NequIP species mapping must give a nonempty model type for every input element.")
    elif any(value is not None for value in nequip_options):
        raise ValueError("NequIP-specific options can only be used with the NequIP engine.")
    if config.engine == "orb":
        if config.method.upper() != "ORB-V3-CONSERVATIVE-INF-OMAT" or config.basis.lower() != "none":
            raise ValueError("ORB requires method orb-v3-conservative-inf-omat and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("ORB requires charge 0 and multiplicity 1 as placeholders.")
        if config.orb_device not in (None, "cpu", "cuda"):
            raise ValueError("orb_device must be cpu or cuda.")
        if not isinstance(config.orb_model_path, str) or not Path(config.orb_model_path).is_file():
            raise ValueError("ORB requires a local checkpoint file.")
        try:
            with Path(config.orb_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError("ORB requires a nonempty checkpoint file.")
        except OSError as exc:
            raise ValueError("ORB requires a readable checkpoint file.") from exc
    elif config.orb_model_path is not None or config.orb_device is not None:
        raise ValueError("ORB-specific options can only be used with the ORB engine.")
    if config.engine == "mattersim":
        if config.method.upper() != "MATTERSIM" or config.basis.lower() != "none":
            raise ValueError("MatterSim requires method MatterSim and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("MatterSim requires charge 0 and multiplicity 1 as placeholders.")
        if config.mattersim_device not in (None, "cpu", "cuda"):
            raise ValueError("mattersim_device must be cpu or cuda.")
        if not isinstance(config.mattersim_model_path, str) or not Path(config.mattersim_model_path).is_file():
            raise ValueError("MatterSim requires a local checkpoint file.")
        try:
            with Path(config.mattersim_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError("MatterSim requires a nonempty checkpoint file.")
        except OSError as exc:
            raise ValueError("MatterSim requires a readable checkpoint file.") from exc
    elif config.mattersim_model_path is not None or config.mattersim_device is not None:
        raise ValueError("MatterSim-specific options can only be used with the MatterSim engine.")
    if config.engine == "matgl":
        if config.method.upper() != "M3GNET" or config.basis.lower() != "none":
            raise ValueError("MatGL requires method M3GNet and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("MatGL requires charge 0 and multiplicity 1 as placeholders.")
        if config.matgl_device not in (None, "cpu", "cuda"):
            raise ValueError("matgl_device must be cpu or cuda.")
        if not isinstance(config.matgl_model_dir, str) or not Path(config.matgl_model_dir).is_dir():
            raise ValueError("MatGL requires a local model directory.")
        for name in ("model.json", "model.pt", "state.pt"):
            path = Path(config.matgl_model_dir) / name
            try:
                with path.open("rb") as model_file:
                    if not model_file.read(1):
                        raise ValueError(f"MatGL requires a nonempty {name} file.")
            except OSError as exc:
                raise ValueError(f"MatGL requires a readable {name} file.") from exc
    elif config.matgl_model_dir is not None or config.matgl_device is not None:
        raise ValueError("MatGL-specific options can only be used with the MatGL engine.")
    if config.engine == "uma":
        if config.method.upper() not in ("UMA", "ESEN") or config.basis.lower() != "none":
            raise ValueError("FAIR-Chem requires method UMA or eSEN and basis none.")
        if config.uma_task not in ("omol", "omat", "oc20", "oc22", "oc25", "odac", "omc"):
            raise ValueError("UMA requires a supported task: omol, omat, oc20, oc22, oc25, odac, or omc.")
        if config.method.upper() == "ESEN":
            if config.uma_task != "omol" or config.charge != 0 or config.multiplicity != 1:
                raise ValueError("eSEN currently requires task omol, charge 0, and multiplicity 1.")
            if atoms.pbc.any():
                raise ValueError("eSEN omol requires a non-periodic geometry.")
        if config.uma_task == "omol":
            if not -100 <= config.charge <= 100 or config.multiplicity > 100:
                raise ValueError("UMA omol charge must be between -100 and 100 and multiplicity at most 100.")
        elif config.charge != 0 or config.multiplicity != 1:
            raise ValueError("UMA non-omol tasks require charge 0 and multiplicity 1 as placeholders.")
        if config.uma_device not in (None, "cpu", "cuda"):
            raise ValueError("uma_device must be cpu or cuda.")
        if not isinstance(config.uma_model_path, str) or not Path(config.uma_model_path).is_file():
            raise ValueError("UMA requires a local checkpoint file.")
        try:
            with Path(config.uma_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError("UMA requires a nonempty checkpoint file.")
        except OSError as exc:
            raise ValueError("UMA requires a readable checkpoint file.") from exc
    elif any(value is not None for value in (config.uma_model_path, config.uma_task, config.uma_device)):
        raise ValueError("UMA-specific options can only be used with the UMA engine.")
    if config.engine == "openmm":
        if config.method.upper() != "OPENMM" or config.basis.lower() != "none":
            raise ValueError("OpenMM requires method OpenMM and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("OpenMM requires charge 0 and multiplicity 1 as placeholders.")
        if config.openmm_platform not in (None, "CPU", "Reference", "CUDA", "OpenCL"):
            raise ValueError("openmm_platform must be CPU, Reference, CUDA, or OpenCL.")
        if config.openmm_platform not in (None, "CPU") and config.nprocs != 1:
            raise ValueError("OpenMM nprocs can only exceed 1 on the CPU platform.")
        if not isinstance(config.openmm_system_path, str) or not Path(config.openmm_system_path).is_file():
            raise ValueError("OpenMM requires a local serialized System XML file.")
        try:
            with Path(config.openmm_system_path).open("rb") as system_file:
                if not system_file.read(1):
                    raise ValueError("OpenMM requires a nonempty System XML file.")
        except OSError as exc:
            raise ValueError("OpenMM requires a readable System XML file.") from exc
    elif config.openmm_system_path is not None or config.openmm_platform is not None:
        raise ValueError("OpenMM-specific options can only be used with the OpenMM engine.")
    if config.engine == "gromacs":
        if config.method.upper() != "GROMACS" or config.basis.lower() != "none":
            raise ValueError("GROMACS requires method GROMACS and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("GROMACS requires charge 0 and multiplicity 1 as placeholders.")
        if not isinstance(config.gromacs_tpr_path, str) or not Path(config.gromacs_tpr_path).is_file():
            raise ValueError("GROMACS requires a prepared TPR file.")
        try:
            with Path(config.gromacs_tpr_path).open("rb") as tpr:
                if not tpr.read(1):
                    raise ValueError("GROMACS requires a nonempty TPR file.")
        except OSError as exc:
            raise ValueError("GROMACS requires a readable TPR file.") from exc
    elif config.gromacs_tpr_path is not None:
        raise ValueError("GROMACS-specific options can only be used with the GROMACS engine.")
    if config.engine == "amber":
        if config.method.upper() != "AMBER" or config.basis.lower() != "none":
            raise ValueError("AMBER requires method AMBER and basis none.")
        if config.charge != 0 or config.multiplicity != 1 or config.nprocs != 1:
            raise ValueError("AMBER requires charge 0, multiplicity 1, and nprocs 1.")
        if not isinstance(config.amber_topology_path, str) or not Path(config.amber_topology_path).is_file():
            raise ValueError("AMBER requires a prepared topology file.")
        try:
            with Path(config.amber_topology_path).open("rb") as topology:
                if not topology.read(1):
                    raise ValueError("AMBER requires a nonempty topology file.")
        except OSError as exc:
            raise ValueError("AMBER requires a readable topology file.") from exc
    elif config.amber_topology_path is not None:
        raise ValueError("AMBER-specific options can only be used with the AMBER engine.")
    if config.engine == "chgnet":
        if config.method.upper() != "CHGNET" or config.basis.lower() != "none":
            raise ValueError("CHGNet requires method CHGNet and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("CHGNet requires charge 0 and multiplicity 1 as placeholders.")
        if config.chgnet_device not in (None, "cpu", "cuda"):
            raise ValueError("chgnet_device must be cpu or cuda.")
    elif config.chgnet_device is not None:
        raise ValueError("CHGNet-specific options can only be used with the CHGNet engine.")
    if config.engine == "torchani":
        if config.method.upper() not in ("ANI-2X", "ANI2X") or config.basis.lower() != "none":
            raise ValueError("TorchANI requires method ANI-2x and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("ANI-2x supports only neutral singlets.")
        if set(atoms.get_chemical_symbols()) - {"H", "C", "N", "O", "F", "S", "Cl"}:
            raise ValueError("ANI-2x supports only H, C, N, O, F, S, and Cl.")
        if config.torchani_device not in (None, "cpu", "cuda"):
            raise ValueError("torchani_device must be cpu or cuda.")
    elif config.torchani_device is not None:
        raise ValueError("TorchANI-specific options can only be used with the TorchANI engine.")
    if config.engine in ("mace_off", "mace_mp"):
        engine_name = "MACE-OFF" if config.engine == "mace_off" else "MACE-MP"
        method = "MACE-OFF23" if config.engine == "mace_off" else "MACE-MP"
        if config.method.upper() != method or config.basis.lower() != "none":
            raise ValueError(f"{engine_name} requires method {method} and basis none.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError(f"{engine_name} requires charge 0 and multiplicity 1.")
        if config.engine == "mace_off" and set(atoms.get_chemical_symbols()) - {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}:
            raise ValueError("MACE-OFF23 supports only H, C, N, O, F, P, S, Cl, Br, and I.")
        if config.mace_device not in (None, "cpu", "cuda"):
            raise ValueError("mace_device must be cpu or cuda.")
        if not isinstance(config.mace_model_path, str) or not Path(config.mace_model_path).is_file():
            raise ValueError(f"{engine_name} requires a local checkpoint file.")
        try:
            with Path(config.mace_model_path).open("rb") as model_file:
                if not model_file.read(1):
                    raise ValueError(f"{engine_name} requires a nonempty checkpoint file.")
        except OSError as exc:
            raise ValueError(f"{engine_name} requires a readable checkpoint file.") from exc
    elif config.mace_model_path is not None or config.mace_device is not None:
        raise ValueError("MACE-specific options can only be used with a MACE engine.")
    siesta_options = (config.siesta_vacuum, config.siesta_mesh_cutoff, config.siesta_pseudopotentials)
    if config.engine == "siesta":
        if config.method.upper() != "PBE" or config.basis.upper() not in ("SZ", "DZ", "DZP"):
            raise ValueError("SIESTA requires PBE and an SZ, DZ, or DZP basis.")
        if config.nprocs != 1 or config.charge != 0 or config.multiplicity != 1:
            raise ValueError("SIESTA currently supports only neutral singlets with nprocs=1.")
        for name in ("siesta_vacuum", "siesta_mesh_cutoff"):
            _validate_positive_setting(config, name)
        if not isinstance(config.siesta_pseudopotentials, dict):
            raise ValueError("SIESTA requires a mapping of elements to PSML pseudopotentials.")
        _siesta_valence_electrons(atoms, config.siesta_pseudopotentials)
    elif any(value is not None for value in siesta_options):
        raise ValueError("SIESTA-specific options can only be used with the SIESTA engine.")
    if config.engine == "molpro":
        if config.method.upper() != "HF":
            raise ValueError("Molpro currently supports only HF.")
        if config.basis.lower() not in ("sto-3g", "3-21g", "6-31g", "cc-pvdz", "cc-pvtz"):
            raise ValueError("Molpro basis must be STO-3G, 3-21G, 6-31G, cc-pVDZ, or cc-pVTZ.")
        if config.nprocs != 1 or config.multiplicity != 1:
            raise ValueError("Molpro currently supports only singlets with nprocs=1.")
        if int(atoms.numbers.sum()) - config.charge <= 0:
            raise ValueError("Molpro requires a positive electron count.")
        if np.any(atoms.numbers > 18):
            raise ValueError("Molpro currently supports only elements H through Ar.")
    if config.engine == "cfour":
        if config.method.upper() not in ("HF", "MP2", "CCSD", "CCSD(T)"):
            raise ValueError("CFOUR method must be HF, MP2, CCSD, or CCSD(T).")
        if config.basis.upper() not in ("STO-3G", "3-21G", "6-31G", "PVDZ", "PVTZ"):
            raise ValueError("CFOUR basis must be STO-3G, 3-21G, 6-31G, PVDZ, or PVTZ.")
        if config.nprocs != 1 or config.multiplicity != 1:
            raise ValueError("CFOUR currently supports only singlets with nprocs=1.")
        if int(atoms.numbers.sum()) - config.charge <= 0:
            raise ValueError("CFOUR requires a positive electron count.")
        if not isinstance(config.cfour_genbas, str) or not Path(config.cfour_genbas).is_file():
            raise ValueError("CFOUR requires a readable GENBAS file.")
        try:
            with Path(config.cfour_genbas).open("rb") as basis_file:
                if not basis_file.read(1):
                    raise ValueError("CFOUR requires a nonempty GENBAS file.")
        except OSError as exc:
            raise ValueError("CFOUR requires a readable GENBAS file.") from exc
    elif config.cfour_genbas is not None:
        raise ValueError("CFOUR-specific options can only be used with the CFOUR engine.")
    if config.engine in ("openmolcas", "dalton"):
        engine_name = "OpenMolcas" if config.engine == "openmolcas" else "Dalton"
        if config.method.upper() not in ("HF", "PBE", "B3LYP"):
            raise ValueError(f"{engine_name} method must be HF, PBE, or B3LYP.")
        if config.basis.lower() not in ("sto-3g", "3-21g", "6-31g"):
            raise ValueError(f"{engine_name} basis must be STO-3G, 3-21G, or 6-31G.")
        if config.nprocs != 1 or config.multiplicity != 1:
            raise ValueError(f"{engine_name} currently supports only singlets with nprocs=1.")
        if int(atoms.numbers.sum()) - config.charge <= 0:
            raise ValueError(f"{engine_name} requires a positive electron count.")
    if config.engine == "mopac":
        if config.method.upper() not in ("PM7", "PM6", "PM3", "AM1"):
            raise ValueError("MOPAC method must be PM7, PM6, PM3, or AM1.")
        if config.basis.lower() != "none":
            raise ValueError("MOPAC has no separate basis set; use 'none'.")
        if config.nprocs != 1 or config.multiplicity not in (1, 2):
            raise ValueError("MOPAC currently supports singlets or doublets with nprocs=1.")
    castep_options = (config.castep_vacuum, config.castep_cutoff)
    if config.engine == "castep":
        if config.method.upper() != "PBE" or config.basis.lower() != "plane-wave":
            raise ValueError("CASTEP requires PBE and the 'plane-wave' basis.")
        if config.nprocs != 1 or config.charge != 0 or config.multiplicity != 1:
            raise ValueError("CASTEP currently supports only neutral singlets with nprocs=1.")
        for name in ("castep_vacuum", "castep_cutoff"):
            _validate_positive_setting(config, name)
    elif any(value is not None for value in castep_options):
        raise ValueError("CASTEP-specific options can only be used with the CASTEP engine.")
    if config.engine == "aims":
        if config.method.upper() != "PBE" or config.basis.lower() != "numeric":
            raise ValueError("FHI-aims requires PBE and the 'numeric' basis.")
        if config.nprocs != 1 or config.charge != 0 or config.multiplicity != 1:
            raise ValueError("FHI-aims currently supports only neutral singlets with nprocs=1.")
        if not isinstance(config.aims_species_dir, str) or not Path(config.aims_species_dir).is_dir():
            raise ValueError("FHI-aims requires an existing species_defaults directory.")
        for symbol, number in dict(zip(atoms.get_chemical_symbols(), atoms.numbers)).items():
            path = Path(config.aims_species_dir) / f"{number:02}_{symbol}_default"
            try:
                lines = [line.split("#", 1)[0].split() for line in path.read_text().splitlines()]
                directives = [line for line in lines if line]
                species = [line[1:] for line in directives if line[0].lower() == "species"]
                nuclei = [line[1:] for line in directives if line[0].lower() == "nucleus"]
                if species != [[symbol]] or len(nuclei) != 1 or len(nuclei[0]) != 1 or float(nuclei[0][0]) != number:
                    raise ValueError("Species or nuclear charge does not match")
                if any(line[0].lower() in {
                    "xc", "charge", "spin", "relativistic", "occupation_type", "k_grid",
                    "relax_geometry", "include", "include_spin_orbit", "sc_iter_limit",
                } for line in directives):
                    raise ValueError("Global calculation setting in species file")
            except (OSError, UnicodeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid FHI-aims species file for {symbol}: {path}") from exc
    elif config.aims_species_dir is not None:
        raise ValueError("FHI-aims-specific options can only be used with the aims engine.")
    if config.engine == "gamess_us":
        if config.nprocs != 1:
            raise ValueError("GAMESS-US currently supports only nprocs=1.")
        if config.method.upper() not in ("HF", "PBE", "B3LYP"):
            raise ValueError("GAMESS-US method must be HF, PBE, or B3LYP.")
        if config.basis.lower() not in _GAMESS_BASES:
            raise ValueError("GAMESS-US basis must be STO-3G, 3-21G, or 6-31G.")
    if config.engine == "turbomole":
        if config.nprocs != 1:
            raise ValueError("Turbomole currently supports only nprocs=1.")
        if config.method.upper() not in ("HF", "PBE", "B3LYP"):
            raise ValueError("Turbomole method must be HF, PBE, or B3LYP.")
        if config.multiplicity not in (1, 2):
            raise ValueError("Turbomole currently supports only singlets and doublets.")
    if config.engine == "nwchem":
        if config.nprocs != 1:
            raise ValueError("NWChem currently supports only nprocs=1.")
        if config.method.upper() not in ("HF", "PBE", "B3LYP"):
            raise ValueError("NWChem method must be HF, PBE, or B3LYP.")
    if config.engine == "pyscf" and config.method.upper() not in ("HF", "PBE", "B3LYP"):
        raise ValueError("PySCF method must be HF, PBE, or B3LYP.")
    if config.engine == "qchem":
        if config.method.upper() not in ("HF", "PBE", "B3LYP"):
            raise ValueError("Q-Chem method must be HF, PBE, or B3LYP.")
        if config.basis.lower() in ("gen", "mixed"):
            raise ValueError("Q-Chem requires a built-in basis set.")
    if config.engine == "xtb":
        if config.method.lower() not in (*_XTB_METHODS, "gfn-ff"):
            raise ValueError("xTB method must be GFN0-xTB, GFN1-xTB, GFN2-xTB, or GFN-FF.")
        if config.basis.lower() != "none":
            raise ValueError("xTB has no separate basis set; use 'none'.")
        if config.method.lower() == "gfn-ff":
            if config.multiplicity != 1:
                raise ValueError("GFN-FF requires multiplicity 1 as a placeholder; it does not model spin.")
            if np.any(atoms.numbers > 86):
                raise ValueError("GFN-FF currently supports elements H through Rn.")
    abinit_options = (config.abinit_vacuum, config.abinit_cutoff, config.abinit_pseudopotentials)
    if config.engine == "abinit":
        if config.method.upper() != "PBE" or config.basis.lower() != "plane-wave":
            raise ValueError("ABINIT requires PBE and the 'plane-wave' basis.")
        if config.nprocs != 1 or config.multiplicity != 1:
            raise ValueError("ABINIT currently supports only nprocs=1 and singlets.")
        for name in ("abinit_vacuum", "abinit_cutoff"):
            _validate_positive_setting(config, name)
        pseudos = config.abinit_pseudopotentials
        if not isinstance(pseudos, dict) or set(pseudos) != set(atoms.get_chemical_symbols()):
            raise ValueError("ABINIT requires one PSP8 pseudopotential for each element.")
        valence = 0.0
        for symbol, filename in pseudos.items():
            try:
                if not isinstance(filename, str) or not filename:
                    raise ValueError("Invalid path")
                with Path(filename).open() as file:
                    header = [file.readline().split() for _ in range(6)]
                zatom = float(header[1][0].replace("D", "E").replace("d", "e"))
                zion = float(header[1][1].replace("D", "E").replace("d", "e"))
                if (zatom != atoms.numbers[atoms.get_chemical_symbols().index(symbol)]
                        or not math.isfinite(zion) or not zion.is_integer()
                        or zion <= 0 or zion > zatom
                        or int(header[2][0]) != 8 or int(header[5][0]) not in (0, 1)):
                    raise ValueError("Unsupported PSP8 header")
            except (OSError, UnicodeError, IndexError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid scalar-relativistic PSP8 pseudopotential for {symbol}: {filename}") from exc
            valence += atoms.get_chemical_symbols().count(symbol) * zion
        valence -= config.charge
        if not math.isfinite(valence) or valence <= 0 or not valence.is_integer() or int(valence) % 2:
            raise ValueError("ABINIT charge and singlet multiplicity are inconsistent with pseudopotential valence electrons.")
    elif any(value is not None for value in abinit_options):
        raise ValueError("ABINIT-specific options can only be used with the ABINIT engine.")
    cp2k_options = (config.cp2k_vacuum, config.cp2k_cutoff, config.cp2k_potential)
    if config.engine == "cp2k":
        if config.method.upper() != "PBE":
            raise ValueError("CP2K currently supports only the PBE method.")
        for name in ("cp2k_vacuum", "cp2k_cutoff"):
            _validate_positive_setting(config, name)
        if not isinstance(config.cp2k_potential, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9+*(),._-]*", config.cp2k_potential
        ):
            raise ValueError("cp2k_potential must be a single pseudopotential token.")
    elif any(value is not None for value in cp2k_options):
        raise ValueError("CP2K-specific options can only be used with the CP2K engine.")
    vasp_options = (config.vasp_vacuum, config.vasp_cutoff, config.vasp_setups)
    if config.engine == "vasp":
        if config.method.upper() != "PBE":
            raise ValueError("VASP currently supports only the PBE method.")
        if config.basis.lower() != "plane-wave":
            raise ValueError("VASP uses a plane-wave basis; use 'plane-wave'.")
        for name in ("vasp_vacuum", "vasp_cutoff"):
            _validate_positive_setting(config, name)
        assert config.vasp_cutoff is not None
        if float(f"{config.vasp_cutoff:.6f}") == 0:
            raise ValueError("vasp_cutoff is too small for ASE's VASP input precision.")
        if config.vasp_setups not in ("minimal", "recommended"):
            raise ValueError("vasp_setups must be 'minimal' or 'recommended'.")
    elif any(value is not None for value in vasp_options):
        raise ValueError("VASP-specific options can only be used with the VASP engine.")
    gpaw_options = (config.gpaw_vacuum, config.gpaw_grid_spacing)
    if config.engine == "gpaw":
        if config.method.upper() != "PBE":
            raise ValueError("GPAW currently supports only the PBE method.")
        if config.basis.lower() != "grid":
            raise ValueError("GPAW finite-difference mode uses a grid; use 'grid'.")
        for name in ("gpaw_vacuum", "gpaw_grid_spacing"):
            _validate_positive_setting(config, name)
    elif any(value is not None for value in gpaw_options):
        raise ValueError("GPAW-specific options can only be used with the GPAW engine.")
    espresso_options = (config.espresso_vacuum, config.espresso_ecutwfc,
                        config.espresso_ecutrho, config.espresso_pseudopotentials)
    if config.engine == "espresso":
        if config.method.upper() != "PBE" or config.basis.lower() != "plane-wave":
            raise ValueError("Quantum ESPRESSO requires PBE and the 'plane-wave' basis.")
        for name in ("espresso_vacuum", "espresso_ecutwfc", "espresso_ecutrho"):
            _validate_positive_setting(config, name)
        pseudos = config.espresso_pseudopotentials
        if not isinstance(pseudos, dict) or set(pseudos) != set(atoms.get_chemical_symbols()):
            raise ValueError("Quantum ESPRESSO requires one pseudopotential for each element.")
        for symbol, filename in pseudos.items():
            if not isinstance(filename, str) or not filename or not Path(filename).is_file():
                raise ValueError(f"Quantum ESPRESSO pseudopotential for {symbol} must be an existing file.")
        valence = 0.0
        for symbol, filename in pseudos.items():
            try:
                root = ElementTree.parse(filename).getroot()
                header = root.find("PP_HEADER")
                if root.tag != "UPF" or header is None or not root.get("version", "").startswith("2."):
                    raise ValueError("Expected UPF version 2.")
                if header.get("element", "").strip() != symbol:
                    raise ValueError("Element does not match.")
                if (header.get("has_so", "").strip().lower() in ("true", "t", "1")
                        or header.get("relativistic", "").strip().lower() == "full"):
                    raise ValueError("Spin-orbit pseudopotentials are not supported.")
                charge = float(header.attrib["z_valence"])
                if not math.isfinite(charge) or charge <= 0:
                    raise ValueError("Invalid valence charge.")
            except (OSError, ElementTree.ParseError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid UPF 2 pseudopotential for {symbol}: {filename}") from exc
            valence += atoms.get_chemical_symbols().count(symbol) * charge
        valence -= config.charge
        unpaired = config.multiplicity - 1
        if (not math.isfinite(valence) or not valence.is_integer() or valence <= 0
                or unpaired > valence or (int(valence) - unpaired) % 2):
            raise ValueError("Charge and multiplicity are inconsistent with the pseudopotential valence electrons.")
    elif any(value is not None for value in espresso_options):
        raise ValueError("Quantum ESPRESSO-specific options can only be used with the espresso engine.")
    dftb_options = (config.dftb_slako_dir, config.dftb_max_angular_momentum)
    if config.engine == "dftb":
        if config.method.lower() != "scc-dftb" or config.basis.lower() != "slater-koster":
            raise ValueError("DFTB+ requires method 'SCC-DFTB' and basis 'slater-koster'.")
        if config.multiplicity != 1:
            raise ValueError("DFTB+ currently supports only singlet calculations.")
        angular = config.dftb_max_angular_momentum
        if (not isinstance(angular, dict) or set(angular) != set(atoms.get_chemical_symbols())
                or any(value not in ("s", "p", "d", "f") for value in angular.values())):
            raise ValueError("DFTB+ requires an s, p, d, or f maximum angular momentum for each element.")
        if not isinstance(config.dftb_slako_dir, str) or not Path(config.dftb_slako_dir).is_dir():
            raise ValueError("DFTB+ requires an existing Slater-Koster directory.")
        for first in angular:
            for second in angular:
                path = Path(config.dftb_slako_dir) / f"{first}-{second}.skf"
                if not path.is_file():
                    raise ValueError(f"DFTB+ Slater-Koster file is missing: {path}")
    elif any(value is not None for value in dftb_options):
        raise ValueError("DFTB+-specific options can only be used with the DFTB+ engine.")
    lammps_options = (config.lammps_epsilon, config.lammps_sigma, config.lammps_cutoff)
    if config.engine == "lammps":
        if config.method.lower() != "lj" or config.basis.lower() != "none":
            raise ValueError("LAMMPS requires method 'LJ' and basis 'none'.")
        if config.charge != 0 or config.multiplicity != 1:
            raise ValueError("LAMMPS Lennard-Jones requires charge 0 and multiplicity 1.")
        if config.nprocs != 1:
            raise ValueError("LAMMPS currently supports only nprocs=1.")
        for name in ("lammps_epsilon", "lammps_sigma", "lammps_cutoff"):
            _validate_positive_setting(config, name)
    elif any(value is not None for value in lammps_options):
        raise ValueError("LAMMPS-specific options can only be used with the LAMMPS engine.")
    if len(atoms) == 0 or np.any(atoms.numbers <= 0):
        raise ValueError("A geometry with real atoms is required.")
    if config.engine in ("mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd", "gromacs") and atoms.constraints:
        name = {"mace_mp": "MACE-MP", "chgnet": "CHGNet", "openmm": "OpenMM", "uma": "UMA", "matgl": "MatGL", "mattersim": "MatterSim", "matlantis": "Matlantis", "orb": "ORB", "nequip": "NequIP", "deepmd": "DeePMD-kit", "gromacs": "GROMACS"}[config.engine]
        raise ValueError(f"{name} requires unconstrained geometries.")
    if config.engine not in ("mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd", "gromacs") and (atoms.constraints or atoms.pbc.any()):
        raise ValueError("Only non-periodic, unconstrained geometries are supported.")
    if not np.isfinite(atoms.positions).all():
        raise ValueError("Atomic coordinates must be finite.")
    if config.engine == "amber":
        with np.errstate(over="ignore", invalid="ignore"):
            span = np.ptp(atoms.positions, axis=0)
            maximum_distance = np.linalg.norm(span)
        if not np.isfinite(maximum_distance) or maximum_distance >= 1000:
            raise ValueError("AMBER vacuum geometry must fit within the 1000 Angstrom nonbonded cutoff.")
    if config.engine == "aimnet2":
        hydrogen_positions = atoms.positions[atoms.numbers == 1]
        for i, position in enumerate(hydrogen_positions):
            if np.any(np.linalg.norm(hydrogen_positions[:i] - position, axis=1) < 0.8):
                raise ValueError("AIMNet2 requires H-H distances of at least 0.8 Angstrom.")
    if config.engine == "mace_mp":
        cell = np.asarray(atoms.cell)
        if not np.isfinite(cell).all():
            raise ValueError("MACE-MP cell vectors must be finite.")
        periodic_vectors = cell[atoms.pbc]
        if len(periodic_vectors) and np.linalg.matrix_rank(periodic_vectors) != len(periodic_vectors):
            raise ValueError("MACE-MP periodic cell vectors must be linearly independent.")
    if config.engine == "chgnet":
        if not atoms.pbc.all():
            raise ValueError("CHGNet requires a fully periodic crystal.")
        cell = np.asarray(atoms.cell)
        if not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) != 3:
            raise ValueError("CHGNet requires finite, linearly independent cell vectors.")
    if config.engine == "mattersim":
        cell = np.asarray(atoms.cell)
        if not atoms.pbc.all() or not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) != 3:
            raise ValueError("MatterSim requires a fully periodic crystal with finite, linearly independent cell vectors.")
    if config.engine == "matlantis":
        cell = np.asarray(atoms.cell)
        if not np.isfinite(cell).all() or (atoms.pbc.any() and np.linalg.matrix_rank(cell) != 3):
            raise ValueError("Matlantis requires finite cell vectors and a full-rank periodic cell.")
        if atoms.pbc.any() and not atoms.pbc.all():
            raise ValueError("Matlantis requires fully periodic or nonperiodic boundaries.")
    if config.engine == "orb":
        cell = np.asarray(atoms.cell)
        if not atoms.pbc.all() or not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) != 3:
            raise ValueError("ORB requires a fully periodic crystal with finite, linearly independent cell vectors.")
        if np.any(atoms.numbers >= 118):
            raise ValueError("ORB supports atomic numbers 1 through 117.")
    if config.engine == "uma":
        cell = np.asarray(atoms.cell)
        if not np.isfinite(cell).all() or (atoms.pbc.any() and np.linalg.matrix_rank(cell) != 3):
            raise ValueError("UMA requires finite cell vectors and a full-rank cell for periodic structures.")
    if config.engine == "matgl":
        cell = np.asarray(atoms.cell)
        if not np.isfinite(cell).all() or (atoms.pbc.any() and np.linalg.matrix_rank(cell) != 3):
            raise ValueError("MatGL requires finite cell vectors and a full-rank cell for periodic structures.")
    if config.engine == "deepmd":
        cell = np.asarray(atoms.cell)
        if not np.isfinite(cell).all() or (atoms.pbc.any() and np.linalg.matrix_rank(cell) != 3):
            raise ValueError("DeePMD-kit requires finite cell vectors and a full-rank cell for periodic structures.")
        if atoms.pbc.any() and not atoms.pbc.all():
            raise ValueError("DeePMD-kit requires fully periodic or nonperiodic boundaries.")
    if config.engine == "nequip":
        cell = np.asarray(atoms.cell)
        if not np.isfinite(cell).all() or (atoms.pbc.any() and np.linalg.matrix_rank(cell) != 3):
            raise ValueError("NequIP requires finite cell vectors and a full-rank cell for periodic structures.")
        assert config.nequip_length_units_to_angstrom is not None
        scale = config.nequip_length_units_to_angstrom
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            positions_scaled = atoms.positions / scale
            cell_scaled = cell / scale
            if (not np.isfinite(positions_scaled).all() or not np.isfinite(cell_scaled).all()
                    or not np.allclose(positions_scaled * scale, atoms.positions, rtol=1e-12, atol=0)
                    or not np.allclose(cell_scaled * scale, cell, rtol=1e-12, atol=0)):
                raise ValueError("NequIP length conversion would lose geometry precision.")
    if config.engine == "openmm":
        cell = np.asarray(atoms.cell)
        if not np.isfinite(cell).all():
            raise ValueError("OpenMM cell vectors must be finite.")
        if atoms.pbc.any() and not atoms.pbc.all():
            raise ValueError("OpenMM requires either fully periodic or nonperiodic boundaries.")
        if atoms.pbc.all() and not (
            cell[0, 0] > 0 and cell[1, 1] > 0 and cell[2, 2] > 0
            and cell[0, 1] == 0 and cell[0, 2] == 0 and cell[1, 2] == 0
            and abs(cell[1, 0]) <= cell[0, 0] / 2
            and abs(cell[2, 0]) <= cell[0, 0] / 2
            and abs(cell[2, 1]) <= cell[1, 1] / 2
        ):
            raise ValueError("OpenMM requires reduced triclinic cell vectors.")
    if config.engine == "gromacs":
        cell = np.asarray(atoms.cell)
        if not atoms.pbc.all() or not np.isfinite(cell).all() or not (
            cell[0, 0] > 0 and cell[1, 1] > 0 and cell[2, 2] > 0
            and cell[0, 1] == 0 and cell[0, 2] == 0 and cell[1, 2] == 0
            and abs(cell[1, 0]) <= cell[0, 0] / 2
            and abs(cell[2, 0]) <= cell[0, 0] / 2
            and abs(cell[2, 1]) <= cell[1, 1] / 2
        ):
            raise ValueError("GROMACS requires fully periodic, finite, reduced triclinic cell vectors.")
    if config.engine == "lammps":
        if len(set(atoms.get_chemical_symbols())) != 1:
            raise ValueError("LAMMPS Lennard-Jones requires a single element.")
        if len(np.unique(atoms.positions, axis=0)) != len(atoms):
            raise ValueError("LAMMPS Lennard-Jones atoms must not overlap.")
        assert config.lammps_cutoff is not None
        with np.errstate(over="ignore", invalid="ignore"):
            padding = config.lammps_cutoff + 1.0
            relative = atoms.positions - np.min(atoms.positions, axis=0)
            shifted = relative + padding
            cell = np.ptp(atoms.positions, axis=0) + 2 * padding
        if not np.isfinite(cell).all():
            raise ValueError("LAMMPS cell dimensions must be finite.")
        if (not np.all(shifted < cell) or not np.allclose(
                shifted - padding, relative, rtol=1e-12, atol=0)
                or len(np.unique(shifted, axis=0)) != len(atoms)):
            raise ValueError("LAMMPS cell padding would lose coordinate precision.")
    if config.engine in ("abinit", "castep", "siesta"):
        vacuum = {"abinit": config.abinit_vacuum, "castep": config.castep_vacuum,
                  "siesta": config.siesta_vacuum}[config.engine]
        assert vacuum is not None
        with np.errstate(over="ignore", invalid="ignore"):
            relative = atoms.positions - np.min(atoms.positions, axis=0)
            shifted = relative + vacuum
            cell = np.ptp(atoms.positions, axis=0) + 2 * vacuum
        if not np.isfinite(cell).all() or not np.isfinite(shifted).all():
            raise ValueError(f"{config.engine.upper()} cell dimensions and positions must be finite.")
        if (not np.all(shifted < cell) or not np.allclose(
                shifted - vacuum, relative, rtol=1e-12, atol=0)
                or len(np.unique(shifted, axis=0)) != len(np.unique(relative, axis=0))):
            raise ValueError(f"{config.engine.upper()} cell padding would lose coordinate precision.")
    if config.engine in ("cp2k", "vasp", "gpaw", "espresso", "abinit"):
        vacuum = {
            "cp2k": config.cp2k_vacuum,
            "vasp": config.vasp_vacuum,
            "gpaw": config.gpaw_vacuum,
            "espresso": config.espresso_vacuum,
            "abinit": config.abinit_vacuum,
        }[config.engine]
        assert vacuum is not None
        with np.errstate(over="ignore", invalid="ignore"):
            cell = np.ptp(atoms.positions, axis=0) + 2 * float(vacuum)
        if not np.isfinite(cell).all():
            raise ValueError(f"{config.engine.upper()} cell dimensions must be finite.")
    if (config.engine not in ("lammps", "mace_mp", "chgnet", "openmm", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd", "gromacs", "amber")
            and (config.engine != "uma" or config.uma_task == "omol")
            and not (config.engine == "xtb" and config.method.lower() == "gfn-ff")):
        electrons = int(atoms.numbers.sum()) - config.charge
        unpaired = config.multiplicity - 1
        if electrons < 0 or unpaired > electrons or (electrons - unpaired) % 2:
            raise ValueError("Charge and multiplicity are inconsistent with the electron count.")
    executable = shutil.which(config.executable)
    if executable is None:
        raise FileNotFoundError(f"Executable not found or not executable: {config.executable}")
    if config.engine in ("psi4", "pyscf", "gpaw", "adf", "mace_off", "torchani", "mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd", "aimnet2", "aceff", "mlip", "ferminet", "amber"):
        return Path(executable).absolute()
    if config.engine == "turbomole":
        define = Path(executable).absolute()
        if define.name != "define":
            raise ValueError("Turbomole executable must be the path to define.")
        if shutil.which(str(define.with_name("dscf"))) is None:
            raise FileNotFoundError(f"Turbomole dscf executable not found alongside {define}.")
        return define
    if config.engine == "dalton" and not re.fullmatch(r"[A-Za-z0-9_./-]+", str(Path(executable).resolve())):
        raise ValueError("Dalton executable paths may contain only letters, digits, '/', '.', '_' and '-'.")
    return Path(executable).resolve()


def _settings(config: SinglePointConfig) -> dict:
    settings = asdict(config)
    if config.engine != "cp2k":
        for name in ("cp2k_vacuum", "cp2k_cutoff", "cp2k_potential"):
            del settings[name]
    if config.engine != "vasp":
        for name in ("vasp_vacuum", "vasp_cutoff", "vasp_setups"):
            del settings[name]
    if config.engine != "gpaw":
        for name in ("gpaw_vacuum", "gpaw_grid_spacing"):
            del settings[name]
    if config.engine != "espresso":
        for name in ("espresso_vacuum", "espresso_ecutwfc", "espresso_ecutrho", "espresso_pseudopotentials"):
            del settings[name]
    if config.engine != "dftb":
        for name in ("dftb_slako_dir", "dftb_max_angular_momentum"):
            del settings[name]
    if config.engine != "lammps":
        for name in ("lammps_epsilon", "lammps_sigma", "lammps_cutoff"):
            del settings[name]
    if config.engine != "abinit":
        for name in ("abinit_vacuum", "abinit_cutoff", "abinit_pseudopotentials"):
            del settings[name]
    if config.engine != "aims":
        del settings["aims_species_dir"]
    if config.engine != "castep":
        for name in ("castep_vacuum", "castep_cutoff"):
            del settings[name]
    if config.engine != "cfour":
        del settings["cfour_genbas"]
    if config.engine != "siesta":
        for name in ("siesta_vacuum", "siesta_mesh_cutoff", "siesta_pseudopotentials"):
            del settings[name]
    if config.engine not in ("mace_off", "mace_mp"):
        for name in ("mace_model_path", "mace_device"):
            del settings[name]
    if config.engine != "torchani":
        del settings["torchani_device"]
    if config.engine != "chgnet":
        del settings["chgnet_device"]
    if config.engine != "openmm":
        for name in ("openmm_system_path", "openmm_platform"):
            del settings[name]
    if config.engine != "uma":
        for name in ("uma_model_path", "uma_task", "uma_device"):
            del settings[name]
    if config.engine != "matgl":
        for name in ("matgl_model_dir", "matgl_device"):
            del settings[name]
    if config.engine != "mattersim":
        for name in ("mattersim_model_path", "mattersim_device"):
            del settings[name]
    if config.engine != "matlantis":
        for name in ("matlantis_model_version", "matlantis_allow_remote"):
            del settings[name]
    if config.engine != "orb":
        for name in ("orb_model_path", "orb_device"):
            del settings[name]
    if config.engine != "nequip":
        for name in ("nequip_model_path", "nequip_device", "nequip_energy_units_to_ev",
                     "nequip_length_units_to_angstrom", "nequip_species_map"):
            del settings[name]
    if config.engine != "deepmd":
        del settings["deepmd_model_path"]
    if config.engine != "aimnet2":
        del settings["aimnet2_model_path"]
        del settings["aimnet2_device"]
    if config.engine != "aceff":
        del settings["aceff_model_path"]
        del settings["aceff_device"]
    if config.engine != "mlip":
        del settings["mlip_model_path"]
    if config.engine != "lightaimd":
        del settings["lightaimd_basis_path"]
    if config.engine != "ferminet":
        for name in ("ferminet_iterations", "ferminet_batch_size", "ferminet_pretrain_iterations"):
            del settings[name]
    if config.engine != "gromacs":
        del settings["gromacs_tpr_path"]
    if config.engine != "amber":
        del settings["amber_topology_path"]
    if config.dftd4_python is None:
        del settings["dftd4_python"]
    return settings


def _run_siesta(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    assert config.siesta_vacuum is not None
    assert config.siesta_mesh_cutoff is not None
    assert config.siesta_pseudopotentials is not None
    write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    symbols = atoms.get_chemical_symbols()
    species = list(dict.fromkeys(symbols))
    copies = {}
    for symbol in species:
        path = output / f"{symbol}.psml"
        shutil.copyfile(config.siesta_pseudopotentials[symbol], path)
        copies[symbol] = str(path)
    electrons = _siesta_valence_electrons(atoms, copies)
    lengths = np.ptp(atoms.positions, axis=0) + 2 * config.siesta_vacuum
    positions = atoms.positions - np.min(atoms.positions, axis=0) + config.siesta_vacuum
    species_lines = "\n".join(
        f"{i + 1} {int(atoms.numbers[symbols.index(symbol)])} {symbol}"
        for i, symbol in enumerate(species)
    )
    coordinates = "\n".join(
        " ".join(f"{value:.17e}" for value in position) + f" {species.index(symbol) + 1}"
        for symbol, position in zip(symbols, positions)
    )
    (output / "siesta.fdf").write_text(
        f"SystemName ASE-single-point\nSystemLabel calculation\nNumberOfAtoms {len(atoms)}\n"
        f"NumberOfSpecies {len(species)}\n%block ChemicalSpeciesLabel\n{species_lines}\n"
        "%endblock ChemicalSpeciesLabel\nLatticeConstant 1.0 Ang\n%block LatticeVectors\n"
        f"{lengths[0]:.17e} 0.0 0.0\n0.0 {lengths[1]:.17e} 0.0\n0.0 0.0 {lengths[2]:.17e}\n"
        "%endblock LatticeVectors\nAtomicCoordinatesFormat Ang\n"
        f"%block AtomicCoordinatesAndAtomicSpecies\n{coordinates}\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
        f"XC.functional GGA\nXC.authors PBE\nPAO.BasisSize {config.basis.upper()}\n"
        f"MeshCutoff {config.siesta_mesh_cutoff:.17g} Ry\n"
        "MaxSCFIterations 100\nSCF.MustConverge true\nElectronicTemperature 1 K\n"
        "Spin non-polarized\nNetCharge 0.0\nMD.NumCGsteps 0\n"
    )
    log_path = output / "siesta.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), "siesta.fdf"], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"SIESTA failed; inspect {log_path}") from exc
    text = log_path.read_text(errors="replace")
    converged = list(re.finditer(r"(?m)^[ \t]*SCF cycle converged after[ \t]+\d+[ \t]+iterations[ \t]*$", text))
    blocks = list(re.finditer(r"(?m)^siesta:[ \t]*Final energy \(eV\):[ \t]*$", text))
    totals = list(re.finditer(r"(?m)^siesta:[ \t]*Total[ \t]*=[ \t]*(\S+)[ \t]*$", text))
    end = list(re.finditer(r"(?m)^>> End of run:", text))
    if len(converged) != 1:
        raise RuntimeError(f"SIESTA did not report SCF convergence; inspect {log_path}")
    if (len(blocks) != 1 or len(totals) != 1 or len(end) != 1
            or not converged[0].end() < blocks[0].start() < totals[0].start() < end[0].start()
            or not re.search(r"(?m)^Job completed[ \t]*$", text[end[0].end():])):
        raise RuntimeError(f"SIESTA did not report one final energy and normal termination; inspect {log_path}")
    counts = re.findall(r"(?m)^Total number of electrons:[ \t]*(\S+)[ \t]*$", text)
    try:
        energy = float(totals[0].group(1).replace("D", "E").replace("d", "e"))
        count = float(counts[0]) if len(counts) == 1 else float("nan")
    except ValueError as exc:
        raise RuntimeError(f"SIESTA reported invalid energy or electron count; inspect {log_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"SIESTA did not return a finite energy; inspect {log_path}")
    if (not math.isfinite(count) or count != electrons
            or not re.search(r"(?m)^redata:[ \t]*Spin configuration[ \t]*=[ \t]*none[ \t]*$", text)):
        raise RuntimeError(f"SIESTA reported unexpected electron count or spin; inspect {log_path}")
    versions = re.findall(r"(?m)^Version[ \t]*:[ \t]*(\S+)[ \t]*$", text)
    if len(versions) != 1:
        raise RuntimeError(f"SIESTA did not report one version; inspect {log_path}")
    return energy, versions[0]


def _parse_molpro_output(text: str, electrons: int, log_path: Path) -> tuple[float, str]:
    versions = re.findall(r"(?m)^[ \t]*Version[ \t]+([\d.]+)[ \t]+linked\b", text)
    headers = list(re.finditer(r"(?m)^1?PROGRAM[ \t]+\*[ \t]+RHF-SCF \(CLOSED SHELL\)", text))
    energies = list(re.finditer(r"(?m)^[ \t]*!RHF STATE 1\.1 Energy[ \t]+(\S+)[ \t]*$", text))
    counts = re.findall(r"(?m)^[ \t]*NUMBER OF ELECTRONS:[ \t]*(\d+)\+[ \t]*(\d+)-", text)
    if len(versions) != 1:
        raise RuntimeError(f"Molpro did not report one version; inspect {log_path}")
    if len(counts) != 1 or tuple(map(int, counts[0])) != (electrons // 2, electrons // 2):
        raise RuntimeError(f"Molpro reported an unexpected electron count or spin; inspect {log_path}")
    if (len(headers) != 1 or len(energies) != 1 or headers[0].end() >= energies[0].start()
            or not re.search(r"(?m)^[ \t]*Variable memory released[ \t]*$", text[energies[0].end():])
            or re.search(r"(?im)^[ \t]*(?:NO CONVERGENCE|NOT CONVERGED|SCF FAILED|ERROR EXIT)\b", text)):
        raise RuntimeError(f"Molpro did not report one completed RHF calculation; inspect {log_path}")
    block = text[headers[0].end():energies[0].start()]
    thresholds = re.findall(
        r"(?m)^[ \t]*CONVERGENCE THRESHOLDS:[ \t]*(\S+)[ \t]+\(Density\)[ \t]+(\S+)[ \t]+\(Energy\)", block,
    )
    tables = re.split(r"(?m)^[ \t]*ITERATION[ \t]+DDIFF[ \t]+GRAD[ \t]+ENERGY\b[^\n]*\n", block)
    if len(thresholds) != 1 or len(tables) != 2 or not re.search(r"(?m)^[ \t]*Final occupancy:", tables[-1]):
        raise RuntimeError(f"Molpro did not report SCF convergence data; inspect {log_path}")
    rows = []
    for line in tables[-1].splitlines():
        if not line.strip():
            if rows:
                break
            continue
        fields = line.split()
        if len(fields) < 4 or not fields[0].isdigit():
            break
        rows.append(fields[:4])
    def number(value: str) -> float:
        return float(value.replace("D", "E").replace("d", "e"))

    try:
        density_limit, energy_limit = map(number, thresholds[0])
        parsed_rows = [(int(row[0]), number(row[1]), number(row[2]), number(row[3])) for row in rows]
        energy = number(energies[0].group(1))
    except ValueError as exc:
        raise RuntimeError(f"Molpro reported invalid SCF data; inspect {log_path}") from exc
    if (len(parsed_rows) < 2 or [row[0] for row in parsed_rows] != list(range(1, len(parsed_rows) + 1))
            or not all(math.isfinite(value) for row in parsed_rows for value in row[1:])
            or not all(math.isfinite(value) and value > 0 for value in (density_limit, energy_limit))
            or not math.isfinite(energy)):
        raise RuntimeError(f"Molpro reported invalid SCF data; inspect {log_path}")
    last, previous = parsed_rows[-1], parsed_rows[-2]
    if (last[1] < 0 or last[1] > density_limit * 1.01
            or abs(last[3] - previous[3]) > energy_limit * 1.01 + 1e-8
            or abs(last[3] - energy) > 1e-7):
        raise RuntimeError(f"Molpro did not report a converged SCF energy; inspect {log_path}")
    return energy * Hartree, versions[0]


def _run_molpro(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    (output / "calculation.inp").write_text(
        "symmetry,nosym\norient,noorient\ngeometry=geometry.xyz\n"
        f"basis={config.basis}\n{{rhf;wf,charge={config.charge},spin=0,sym=1}}\n"
    )
    log_path = output / "molpro-launcher.log"
    result_path = output / "calculation.out"
    env = os.environ.copy()
    env.pop("MOLPRO_OPTIONS", None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run(
                [str(executable), "-n", "1", "-d", ".", "-W", ".", "-I", ".",
                 "--nouse-logfile", "--no-xml-output", "calculation.inp"],
                cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Molpro failed; inspect {log_path}") from exc
    if not result_path.is_file():
        raise RuntimeError(f"Molpro did not produce output; inspect {log_path}")
    return _parse_molpro_output(result_path.read_text(errors="replace"),
                                int(atoms.numbers.sum()) - config.charge, result_path)


def _parse_cfour_output(text: str, method: str, log_path: Path) -> tuple[float, str]:
    versions = re.findall(r"(?m)^[ \t]*Version[ \t]+([\w.]+)[ \t]*$", text)
    if len(versions) != 1:
        raise RuntimeError(f"CFOUR did not report one version; inspect {log_path}")
    convergence = list(re.finditer(r"(?m)^[ \t]*SCF has converged\.[ \t]*$", text))
    energies = list(re.finditer(
        r"(?m)^[ \t]*The final electronic energy is[ \t]+(\S+)[ \t]+a\.u\.[ \t]*$", text,
    ))
    statuses = list(re.finditer(
        r"(?m)^--executable[ \t]+(\S+)[ \t]+finished with status[ \t]+(-?\d+)\b", text,
    ))
    if len(convergence) != 1:
        raise RuntimeError(f"CFOUR did not report SCF convergence; inspect {log_path}")
    if (len(energies) != 1 or not convergence[0].end() < energies[0].start()
            or not re.search(r"(?m)^[ \t]*This computation required\b", text[energies[0].end():])
            or any(int(status.group(2)) != 0 for status in statuses)
            or not any(status.group(1) == "xvscf"
                       and convergence[0].end() < status.start() < energies[0].start()
                       for status in statuses)):
        raise RuntimeError(f"CFOUR did not report normal termination; inspect {log_path}")
    cc_convergence = []
    if method in ("CCSD", "CCSD(T)"):
        cc_convergence = list(re.finditer(r"(?m)^[ \t]*The CC iterations have converged\.[ \t]*$", text))
        if (len(cc_convergence) != 1 or not convergence[0].end() < cc_convergence[0].start() < energies[0].start()
                or not any(status.group(1) == "xvcc" and status.start() < energies[0].start()
                           for status in statuses)):
            raise RuntimeError(f"CFOUR did not report coupled-cluster convergence; inspect {log_path}")
    energy_patterns = {
        "HF": r"(?m)^[ \t]*E\(SCF\)[ \t]*=[ \t]*(\S+)",
        "MP2": r"(?m)^[ \t]*Total MP2 energy[ \t]*=[ \t]*(\S+)[ \t]+a\.u\.",
        "CCSD": r"(?m)^[ \t]*The total energy is[ \t]+(\S+)[ \t]+a\.u\.",
        "CCSD(T)": r"(?m)^[ \t]*E\(CCSD\(T\)\)[ \t]*=[ \t]*(\S+)",
    }
    method_energies = list(re.finditer(energy_patterns[method], text))
    if len(method_energies) != 1 or not convergence[0].end() < method_energies[0].start() < energies[0].start():
        raise RuntimeError(f"CFOUR did not report one {method} energy; inspect {log_path}")
    if method in ("CCSD", "CCSD(T)") and (
        not cc_convergence[0].end() < method_energies[0].start()
        or not any(status.group(1) == "xvcc"
                   and method_energies[0].end() < status.start() < energies[0].start()
                   for status in statuses)
    ):
        raise RuntimeError(f"CFOUR did not report a converged {method} energy; inspect {log_path}")
    if method == "MP2" and not any(
        status.group(1) == "xintprc" and method_energies[0].end() < status.start() < energies[0].start()
        for status in statuses
    ):
        raise RuntimeError(f"CFOUR did not report successful MP2 completion; inspect {log_path}")
    try:
        energy, method_energy = (
            float(match.group(1).replace("D", "E").replace("d", "e"))
            for match in (energies[0], method_energies[0])
        )
    except ValueError as exc:
        raise RuntimeError(f"CFOUR reported an invalid energy; inspect {log_path}") from exc
    if not math.isfinite(energy) or not math.isfinite(method_energy):
        raise RuntimeError(f"CFOUR did not return a finite energy; inspect {log_path}")
    if not math.isclose(energy, method_energy, rel_tol=0.0, abs_tol=1e-8):
        raise RuntimeError(f"CFOUR final and {method} energies differ; inspect {log_path}")
    return energy * Hartree, versions[0]


def _run_cfour(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    coordinates = "\n".join(
        f"{symbol} " + " ".join(f"{value:.17g}" for value in position)
        for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions)
    )
    method = config.method.upper()
    level = {"HF": "SCF", "MP2": "MP2", "CCSD": "CCSD", "CCSD(T)": "CCSD[T]"}[method]
    (output / "ZMAT").write_text(
        "ASE single-point calculation\n" + coordinates + "\n\n"
        f"*CFOUR(COORD=CARTESIAN,UNITS=ANGSTROM,BASIS={config.basis.upper()}\n"
        f"CALC_LEVEL={level},CHARGE={config.charge},MULTIPLICITY=1,REFERENCE=RHF\n"
        "SYMMETRY=OFF,DERIV_LEVEL=ZERO,FROZEN_CORE=OFF,CC_PROGRAM=VCC)\n\n"
    )
    assert config.cfour_genbas is not None
    shutil.copyfile(config.cfour_genbas, output / "GENBAS")
    log_path = output / "cfour.log"
    env = os.environ.copy()
    env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", os.defpath)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable)], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"CFOUR failed; inspect {log_path}") from exc
    return _parse_cfour_output(log_path.read_text(errors="replace"), method, log_path)


def _run_dalton(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    symbols = atoms.get_chemical_symbols()
    species = list(dict.fromkeys(symbols))
    lines = [
        "BASIS", config.basis.upper(), "ASE single-point calculation", "Molecular geometry",
        f"Atomtypes={len(species)} Charge={config.charge} Nosymmetry Angstrom",
    ]
    for symbol in species:
        indices = [index for index, value in enumerate(symbols) if value == symbol]
        lines.append(f"Charge={int(atoms.numbers[indices[0]])}.0 Atoms={len(indices)}")
        lines.extend(f"{symbol} " + " ".join(f"{value:.17g}" for value in atoms.positions[index])
                     for index in indices)
    (output / "calculation.mol").write_text("\n".join(lines) + "\n")
    method = ".HF\n" if config.method.upper() == "HF" else f".DFT\n{config.method.upper()}\n"
    (output / "calculation.dal").write_text(
        "**DALTON INPUT\n.RUN WAVE FUNCTIONS\n**WAVE FUNCTIONS\n" + method + "**END OF DALTON INPUT\n"
    )
    log_path = output / "dalton-launcher.log"
    result_path = output / "calculation.out"
    env = os.environ.copy()
    for name in ("DALTON_LAUNCHER", "DALTON_NUM_MPI_PROCS", "DALTON_NODELIST",
                 "DALTON_USE_GLOBAL_SCRATCH", "OUTFIL"):
        env.pop(name, None)
    env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", os.defpath)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run(
                [str(executable), "-D", "-noappend", "-noarch", "-t", str(output / "scratch"),
                 "-N", "1", "-omp", "1", "calculation"],
                cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Dalton failed; inspect {log_path}") from exc
    if not result_path.is_file():
        raise RuntimeError(f"Dalton did not produce output; inspect {log_path}")
    text = result_path.read_text(errors="replace")
    convergence = list(re.finditer(r"(?m)^@\s+Converged SCF energy, gradient:\s+(\S+)\s+\S+\s*$", text))
    label = "HF" if config.method.upper() == "HF" else "DFT"
    energies = list(re.finditer(rf"(?m)^@\s+Final {label} energy:\s+(\S+)\s*$", text))
    termination = list(re.finditer(r"(?m)^\s*\|\s*End of Wave Function Section \(SIRIUS\)\s*\|\s*$", text))
    if len(convergence) != 1:
        raise RuntimeError(f"Dalton did not report SCF convergence; inspect {result_path}")
    if (len(energies) != 1 or len(termination) != 1
            or not convergence[0].end() < energies[0].start() < termination[0].start()
            or not re.search(r"(?m)^\s*Total wall time used in DALTON:", text[termination[0].end():])):
        raise RuntimeError(f"Dalton did not report one final energy and normal termination; inspect {result_path}")
    try:
        energy, converged_energy = (
            float(match.group(1).replace("D", "E").replace("d", "e"))
            for match in (energies[0], convergence[0])
        )
    except ValueError as exc:
        raise RuntimeError(f"Dalton reported an invalid energy; inspect {result_path}") from exc
    if not math.isfinite(energy) or not math.isfinite(converged_energy):
        raise RuntimeError(f"Dalton did not return a finite energy; inspect {result_path}")
    if not math.isclose(energy, converged_energy, rel_tol=0.0, abs_tol=1e-8):
        raise RuntimeError(f"Dalton final and converged SCF energies differ; inspect {result_path}")
    versions = re.findall(r"(?m)^\s*This is output from DALTON (?:release )?(\S+)", text)
    if len(versions) != 1:
        raise RuntimeError(f"Dalton did not report one version; inspect {result_path}")
    return energy * Hartree, versions[0]


def _run_openmolcas(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    functional = "" if config.method.upper() == "HF" else f"  KSDFT = {config.method.upper()}\n"
    (output / "calculation.input").write_text(
        "&GATEWAY\n  COORD = geometry.xyz\n"
        f"  BASIS = {config.basis.upper()}\n  GROUP = NOSYM\n"
        f"&SEWARD\n&SCF\n  CHARGE = {config.charge}\n{functional}  ITERATIONS = 100\n"
    )
    log_path = output / "openmolcas.log"
    env = os.environ.copy()
    env.update({
        "Project": "calculation", "MOLCAS_PROJECT": "calculation",
        "WorkDir": str(output / "scratch"), "CurrDir": str(output),
        "MOLCAS_NPROCS": "1", "MOLCAS_THREADS": "1",
        "MOLCAS_NEW_WORKDIR": "NO", "MOLCAS_KEEP_WORKDIR": "YES",
    })
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), "-ign", "calculation.input"], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"OpenMolcas failed; inspect {log_path}") from exc
    text = log_path.read_text(errors="replace")
    if len(re.findall(r"(?m)^\s*\.# Happy landing! #\.\s*$", text)) != 1:
        raise RuntimeError(f"OpenMolcas did not report normal termination; inspect {log_path}")
    completed = list(re.finditer(
        r"(?mi)^--- Stop Module:\s*scf\b[^\n]*/rc=_RC_ALL_IS_WELL_\s*---\s*$", text,
    ))
    convergence = list(re.finditer(r"(?m)^\s*Convergence after\s+\d+\s+Macro Iterations\s*$", text))
    energy_label = "SCF" if config.method.upper() == "HF" else "KS-DFT"
    energies = list(re.finditer(rf"(?m)^::\s*Total {energy_label} energy\s+(\S+)\s*$", text))
    if len(completed) != 1 or len(convergence) != 1:
        raise RuntimeError(f"OpenMolcas did not report SCF convergence; inspect {log_path}")
    if (len(energies) != 1
            or not convergence[0].end() < energies[0].start() < completed[0].start()):
        raise RuntimeError(f"OpenMolcas did not report one final SCF energy; inspect {log_path}")
    try:
        energy = float(energies[0].group(1).replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise RuntimeError(f"OpenMolcas reported an invalid energy; inspect {log_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"OpenMolcas did not return a finite energy; inspect {log_path}")
    versions = re.findall(r"(?m)^\s*OPENMOLCAS[A-Z]*\s+version:\s*(\S+)", text)
    if len(versions) != 1:
        raise RuntimeError(f"OpenMolcas did not report one version; inspect {log_path}")
    return energy * Hartree, versions[0]


def _run_mopac(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    write(output / "geometry.xyz", atoms, format="xyz")
    spin = " UHF DOUBLET" if config.multiplicity == 2 else ""
    coordinates = "\n".join(
        f"{symbol} " + " ".join(f"{value:.17g} 0" for value in position)
        for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions)
    )
    (output / "calculation.mop").write_text(
        f"{config.method.upper()} 1SCF XYZ CHARGE={config.charge}{spin}\n"
        f"ASE single-point calculation\n\n{coordinates}\n"
    )
    log_path = output / "mopac.log"
    result_path = output / "calculation.out"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), "calculation.mop"], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"MOPAC failed; inspect {log_path} and {result_path}") from exc
    try:
        text = result_path.read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError(f"MOPAC did not produce output; inspect {log_path}") from exc
    convergence = list(re.finditer(r"(?m)^\s*SCF FIELD WAS ACHIEVED\s*$", text))
    termination = list(re.finditer(r"(?m)^\s*\*\s*JOB ENDED NORMALLY\s*\*\s*$", text))
    energies = list(re.finditer(r"(?m)^\s*FINAL HEAT OF FORMATION\s*=\s*(\S+)\s+KCAL/MOL\b", text))
    if len(termination) != 1:
        raise RuntimeError(f"MOPAC did not report normal termination; inspect {result_path}")
    if len(convergence) != 1:
        raise RuntimeError(f"MOPAC did not report SCF convergence; inspect {result_path}")
    if (len(energies) != 1
            or not convergence[0].end() < energies[0].start() < termination[0].start()):
        raise RuntimeError(f"MOPAC did not report one final heat of formation; inspect {result_path}")
    try:
        energy = float(energies[0].group(1).replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise RuntimeError(f"MOPAC reported an invalid heat of formation; inspect {result_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"MOPAC did not return a finite heat of formation; inspect {result_path}")
    versions = re.findall(r"(?m)^\s*\*+\s*MOPAC v(\d+(?:\.\d+)+)\s*\*+\s*$", text)
    if len(versions) != 1 or int(versions[0].split(".")[0]) < 22:
        raise RuntimeError(f"MOPAC requires version 22 or newer; inspect {result_path}")
    methods = re.findall(r"(?m)^\s*(\S+)\s+CALCULATION RESULTS\s*$", text)
    charges = re.findall(r"(?m)^\s*\*\s*CHARGE ON SYSTEM\s*=\s*([+-]?\d+)\s*$", text)
    if (methods != [config.method.upper()] or len(charges) != 1
            or int(charges[0]) != config.charge
            or "1SCF WAS SPECIFIED, SO BFGS WAS NOT USED" not in text):
        raise RuntimeError(f"MOPAC did not report the requested calculation; inspect {result_path}")
    if config.multiplicity == 1:
        spin_ok = len(re.findall(r"(?m)^\s*RHF CALCULATION, NO\. OF DOUBLY OCCUPIED LEVELS\s*=\s*[1-9]\d*\s*$", text)) == 1
    else:
        counts = re.findall(
            r"(?m)^\s*UHF CALCULATION, NO\. OF ALPHA ELECTRONS\s*=\s*(\d+)\s*\n"
            r"\s*NO\. OF BETA\s+ELECTRONS\s*=\s*(\d+)\s*$", text,
        )
        spin_ok = len(counts) == 1 and int(counts[0][0]) - int(counts[0][1]) == 1
    if not spin_ok:
        raise RuntimeError(f"MOPAC did not report the requested spin state; inspect {result_path}")
    return energy * kcal / mol, versions[0]


def _run_castep(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    assert config.castep_vacuum is not None and config.castep_cutoff is not None
    write(output / "geometry.xyz", atoms, format="xyz")
    cell = np.ptp(atoms.positions, axis=0) + 2 * config.castep_vacuum
    positions = atoms.positions - np.min(atoms.positions, axis=0) + config.castep_vacuum
    lattice = "\n".join(" ".join(f"{value:.17g}" for value in row) for row in np.diag(cell))
    coordinates = "\n".join(
        f"{symbol} " + " ".join(f"{value:.17g}" for value in position)
        for symbol, position in zip(atoms.get_chemical_symbols(), positions)
    )
    (output / "calculation.cell").write_text(
        f"%block lattice_cart\nang\n{lattice}\n%endblock lattice_cart\n"
        f"%block positions_abs\nang\n{coordinates}\n%endblock positions_abs\n"
        "%block species_pot\nC19\n%endblock species_pot\n"
        "kpoint_mp_grid : 1 1 1\nkpoint_mp_offset : 0 0 0\n"
    )
    (output / "calculation.param").write_text(
        f"task : energy\nxc_functional : PBE\ncut_off_energy : {config.castep_cutoff:.17g} eV\n"
        "spin_polarized : false\nfix_occupancy : true\n"
        "elec_energy_tol : 1e-5 eV\nelec_convergence_win : 3\nmax_scf_cycles : 100\n"
    )
    log_path = output / "castep.log"
    result_path = output / "calculation.castep"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), "calculation"], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"CASTEP failed; inspect {log_path} and {result_path}") from exc
    try:
        text = result_path.read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError(f"CASTEP did not produce output; inspect {log_path}") from exc
    completion = list(re.finditer(r"(?m)^\s*Finalisation time\s*=", text))
    if len(completion) != 1:
        raise RuntimeError(f"CASTEP did not report normal completion; inspect {result_path}")
    if "SCF cycles performed but system has not reached the groundstate" in text:
        raise RuntimeError(f"CASTEP did not converge its SCF; inspect {result_path}")
    loops = list(re.finditer(r"(?m)^.*SCF loop\s+Energy.*<-- SCF\s*$", text))
    energies = list(re.finditer(r"(?m)^\s*Final energy(?:,\s*E)?\s*=\s*(\S+)\s+eV\s*$", text))
    if (len(loops) != 1 or len(energies) != 1
            or not loops[0].end() < energies[0].start() < completion[0].start()):
        raise RuntimeError(f"CASTEP did not report one SCF and final energy; inspect {result_path}")
    rows = re.findall(r"(?m)^\s*(\d+)\s+(.+?)\s*<-- SCF\s*$", text[loops[0].end():energies[0].start()])
    try:
        steps = [int(step) for step, _ in rows]
        gains = [float(row.split()[-2].replace("D", "E").replace("d", "e")) for _, row in rows]
        energy = float(energies[0].group(1).replace("D", "E").replace("d", "e"))
    except (ValueError, IndexError) as exc:
        raise RuntimeError(f"CASTEP reported invalid SCF data; inspect {result_path}") from exc
    if (len(gains) < 3 or steps[-3:] != list(range(steps[-1] - 2, steps[-1] + 1))
            or any(not math.isfinite(gain) for gain in gains[-2:])):
        raise RuntimeError(f"CASTEP did not converge its SCF energy; inspect {result_path}")
    changes = (0.0, gains[-1], gains[-1] + gains[-2])
    if max(changes) - min(changes) >= 1e-5:
        raise RuntimeError(f"CASTEP did not converge its SCF energy; inspect {result_path}")
    if not math.isfinite(energy):
        raise RuntimeError(f"CASTEP did not return a finite energy; inspect {result_path}")
    versions = re.findall(r"(?im)^.*Welcome to .*?CASTEP version\s+(\S+)", text)
    electrons = re.findall(r"(?im)^\s*number of\s+electrons\s*:\s*(\S+)", text)
    try:
        count = float(electrons[0]) if len(electrons) == 1 else float("nan")
    except ValueError as exc:
        raise RuntimeError(f"CASTEP reported invalid electron count; inspect {result_path}") from exc
    if (not math.isfinite(count) or count <= 0 or not count.is_integer() or int(count) % 2
            or "treating system as non-spin-polarized" not in text):
        raise RuntimeError(f"CASTEP did not report an even, non-spin-polarized electron count; inspect {result_path}")
    if len(versions) != 1:
        raise RuntimeError(f"CASTEP did not report one version; inspect {result_path}")
    return energy, versions[0]


def _run_aims(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    assert config.aims_species_dir is not None
    write(output / "geometry.xyz", atoms, format="xyz")
    atoms.set_initial_charges(None)
    atoms.set_initial_magnetic_moments(None)
    write(output / "geometry.in", atoms, format="aims", write_velocities=False)
    write_control(output / "control.in", atoms, {
        "xc": "pbe", "spin": "none", "charge": 0,
        "relativistic": "atomic_zora scalar", "occupation_type": "integer",
        "sc_iter_limit": 100, "species_dir": config.aims_species_dir,
    })
    log_path = output / "aims.out"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable)], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"FHI-aims failed; inspect {log_path}") from exc
    text = log_path.read_text(errors="replace")
    if "Have a nice day." not in [line.strip() for line in text.splitlines()[-5:]]:
        raise RuntimeError(f"FHI-aims did not report normal termination; inspect {log_path}")
    convergence = "Self-consistency cycle converged."
    if text.count(convergence) != 1:
        raise RuntimeError(f"FHI-aims did not report SCF convergence; inspect {log_path}")
    energies = re.findall(
        r"(?m)^\s*\|\s*Total energy uncorrected\s*:\s*(\S+)\s+eV\s*$",
        text.split(convergence, 1)[1],
    )
    if len(energies) != 1:
        raise RuntimeError(f"FHI-aims did not report one final total energy; inspect {log_path}")
    try:
            energy = float(energies[0].replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise RuntimeError(f"FHI-aims reported an invalid energy; inspect {log_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"FHI-aims did not return a finite energy; inspect {log_path}")
    versions = re.findall(r"(?m)^\s*FHI-aims version\s*:\s*(\S+)", text)
    if not versions:
        versions = re.findall(r"(?m)^\s*Invoking FHI-aims \.\.\.\s*\n\s*Version\s+(\S+)", text)
    if len(versions) != 1:
        raise RuntimeError(f"FHI-aims did not report one version; inspect {log_path}")
    return energy, versions[0]


def _run_abinit(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    assert config.abinit_vacuum is not None
    assert config.abinit_cutoff is not None
    assert config.abinit_pseudopotentials is not None
    write(output / "geometry.xyz", atoms, format="xyz")
    atoms.set_cell(np.ptp(atoms.positions, axis=0) + 2 * config.abinit_vacuum)
    atoms.positions = atoms.positions - np.min(atoms.positions, axis=0) + config.abinit_vacuum
    symbols = atoms.get_chemical_symbols()
    species = sorted(set(symbols), key=lambda symbol: atoms.numbers[symbols.index(symbol)])
    pseudo_dir = output / "pseudo"
    pseudo_dir.mkdir()
    for symbol in species:
        shutil.copyfile(config.abinit_pseudopotentials[symbol], pseudo_dir / f"{symbol}.psp8")
    cell = " ".join(f"{length:.17g}" for length in atoms.cell.lengths())
    znucl = " ".join(str(atoms.numbers[symbols.index(symbol)]) for symbol in species)
    typat = " ".join(str(species.index(symbol) + 1) for symbol in symbols)
    pseudos = ",".join(f"pseudo/{symbol}.psp8" for symbol in species)
    positions = "\n".join(" ".join(f"{x:.17g}" for x in position / Bohr) for position in atoms.positions)
    (output / "abinit.abi").write_text(
        f"acell {cell} angstrom\nrprim 1 0 0 0 1 0 0 0 1\n"
        f"ntypat {len(species)}\nznucl {znucl}\nnatom {len(atoms)}\ntypat {typat}\n"
        f'pseudos "{pseudos}"\nxcart\n{positions}\n'
        f"ecut {config.abinit_cutoff:.17g}\nixc 11\ncharge {config.charge}\n"
        "nsppol 1\noccopt 1\nnsym 1\nkptopt 0\nnkpt 1\nkpt 0 0 0\n"
        "nstep 100\ntoldfe 1.0d-8\ndiemac 2.0\n"
    )
    log_path = output / "abinit.log"
    result_path = output / "abinit.abo"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), "abinit.abi"], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"ABINIT failed; inspect {log_path}") from exc
    try:
        text = result_path.read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError(f"ABINIT did not produce output; inspect {log_path}") from exc
    if "Calculation completed." not in text:
        raise RuntimeError(f"ABINIT did not report normal completion; inspect {result_path}")
    if len(re.findall(r"(?m)^\s*At SCF step\s+\d+,\s+etot is converged\s*:", text)) != 1:
        raise RuntimeError(f"ABINIT did not report SCF convergence; inspect {result_path}")
    energies = re.findall(r"(?m)^\s+etotal\s+(\S+)\s*$", text)
    if len(energies) != 1:
        raise RuntimeError(f"ABINIT did not report one total energy; inspect {result_path}")
    try:
        energy = float(energies[0].replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise RuntimeError(f"ABINIT reported an invalid energy; inspect {result_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"ABINIT did not return a finite energy; inspect {result_path}")
    versions = re.findall(r"(?m)^\.Version\s+(\S+)\s+of ABINIT\b", text)
    if len(versions) != 1:
        raise RuntimeError(f"ABINIT did not report one version; inspect {result_path}")
    return energy * Hartree, versions[0]


def _run_gamess_us(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    reference = "RHF" if config.multiplicity == 1 else "UHF"
    method = config.method.upper()
    contrl = {
        "runtyp": "energy", "scftyp": reference, "icharg": config.charge,
        "mult": config.multiplicity, "units": "angs",
    }
    if method != "HF":
        contrl["dfttyp"] = method
    job = f"gamess_{uuid4().hex[:16]}"
    input_path = output / f"{job}.inp"
    write(input_path, atoms, format="gamess-us-in", contrl=contrl,
          basis=_GAMESS_BASES[config.basis.lower()])
    write(output / "geometry.xyz", atoms, format="xyz")
    log_path = output / "gamess.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run(
                [str(executable), input_path.name], cwd=output, env=env,
                stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"GAMESS-US launcher failed; inspect {log_path}") from exc
    text = log_path.read_text(errors="replace")
    if "EXECUTION OF GAMESS TERMINATED NORMALLY" not in text:
        raise RuntimeError(f"GAMESS-US did not report normal termination; inspect {log_path}")
    energy_label = reference if method == "HF" else f"{reference[0]}-{method}"
    energies = re.findall(
        rf"(?m)^\s*FINAL {re.escape(energy_label)} ENERGY IS\s+(\S+)\s+AFTER\s+\d+\s+ITERATIONS\b", text,
    )
    if (len(energies) != 1 or "DENSITY CONVERGED" not in text
            or re.search(r"SCF (?:IS UNCONVERGED|(?:HAS NOT|DID NOT) CONVERGE)", text, re.I)):
        raise RuntimeError(f"GAMESS-US did not report one converged {energy_label} energy; inspect {log_path}")
    try:
        energy = float(energies[0].replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise RuntimeError(f"GAMESS-US reported an invalid energy; inspect {log_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"GAMESS-US did not return a finite energy; inspect {log_path}")
    versions = set(re.findall(r"(?m)^\s*\*\s*GAMESS VERSION\s*=\s*(.*?)\s*\*\s*$", text))
    if len(versions) != 1 or not next(iter(versions)):
        raise RuntimeError(f"GAMESS-US did not report one version; inspect {log_path}")
    return energy * Hartree, versions.pop()


def _run_turbomole(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> float:
    method = config.method.upper()
    params = TurbomoleParameters(**{
        "basis set name": config.basis,
        "total charge": config.charge,
        "multiplicity": config.multiplicity,
        "uhf": config.multiplicity > 1,
        "use dft": method != "HF",
        "density functional": {"HF": None, "PBE": "pbe", "B3LYP": "b3-lyp"}[method],
    })
    params.verify()
    define_input = params.get_define_str(len(atoms))
    write(output / "geometry.xyz", atoms, format="xyz")
    write(output / "coord", atoms, format="turbomole")
    (output / "define.in").write_text(define_input)
    env = os.environ.copy()
    env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", "")
    env.pop("PARA_ARCH", None)
    env.pop("PARNODES", None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    for program, input_text in ((executable, define_input), (executable.with_name("dscf"), "")):
        log_path = output / f"{program.name}.log"
        with log_path.open("w") as log:
            result = subprocess.run(
                [str(program)], input=input_text, cwd=output, env=env,
                stdout=log, stderr=subprocess.PIPE, text=True, check=False,
            )
            log.write("\n" + result.stderr)
        if result.returncode or "abnormally" in result.stderr or "ended normally" not in result.stderr:
            raise RuntimeError(f"Turbomole {program.name} failed; inspect {log_path}")
    if (output / "dscf_problem").exists():
        raise RuntimeError(f"Turbomole SCF failed to converge; inspect {output / 'dscf.log'}")
    energy_path = output / "energy"
    try:
        lines = energy_path.read_text().splitlines()
        if not lines or not lines[0].strip().startswith("$energy"):
            raise ValueError("Missing energy data group")
        end = next(i for i, line in enumerate(lines) if line.strip() == "$end")
        rows = [line.split() for line in lines[1:end] if line.strip()]
        energy = float(rows[-1][1].replace("D", "E").replace("d", "e"))
    except (OSError, IndexError, ValueError, StopIteration) as exc:
        raise RuntimeError(f"Cannot read Turbomole energy; inspect {energy_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"Turbomole did not return a finite energy; inspect {energy_path}")
    return energy * Hartree


def _run_lammps(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    assert config.lammps_epsilon is not None
    assert config.lammps_sigma is not None
    assert config.lammps_cutoff is not None
    write(output / "geometry.xyz", atoms, format="xyz")
    work = atoms.copy()
    padding = config.lammps_cutoff + 1.0
    work.positions = atoms.positions - np.min(atoms.positions, axis=0) + padding
    work.set_cell(np.ptp(atoms.positions, axis=0) + 2 * padding)
    write(output / "lammps.data", work, format="lammps-data", atom_style="atomic", units="metal")
    (output / "lammps.in").write_text(
        "units metal\natom_style atomic\nboundary f f f\nread_data lammps.data\n"
        "mass 1 1.0\n"
        f"pair_style lj/cut {config.lammps_cutoff:.17g}\n"
        f"pair_coeff 1 1 {config.lammps_epsilon:.17g} {config.lammps_sigma:.17g}\n"
        "pair_modify shift no tail no\n"
        "thermo_style custom step pe\nthermo_modify norm no\nthermo 1\nrun 0\n"
        'print "ASE_WORKFLOWS_ENERGY $(pe:%.17g)"\n'
    )
    log_path = output / "lammps.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    with log_path.open("w") as log:
        try:
            subprocess.run(
                [str(executable), "-in", "lammps.in", "-log", "none"],
                cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"LAMMPS failed; inspect {log_path}") from exc
    text = log_path.read_text(errors="replace")
    if "Total wall time:" not in text:
        raise RuntimeError(f"LAMMPS did not report normal completion; inspect {log_path}")
    energies = re.findall(r"(?m)^ASE_WORKFLOWS_ENERGY\s+(\S+)\s*$", text)
    if len(energies) != 1:
        raise RuntimeError(f"LAMMPS did not report one potential energy; inspect {log_path}")
    try:
        energy = float(energies[0])
    except ValueError as exc:
        raise RuntimeError(f"LAMMPS reported an invalid energy; inspect {log_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"LAMMPS did not return a finite energy; inspect {log_path}")
    versions = re.findall(r"(?m)^LAMMPS \(([^()\r\n]+)\)", text)
    if len(versions) != 1:
        raise RuntimeError(f"LAMMPS did not report one version; inspect {log_path}")
    return energy, versions[0]


def _run_qchem(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    geometry = "\n".join(
        f"{atom.symbol} " + " ".join(f"{coordinate:.16g}" for coordinate in atom.position)
        for atom in atoms
    )
    unrestricted = "true" if config.multiplicity > 1 else "false"
    (output / "qchem.in").write_text(
        f"$molecule\n{config.charge} {config.multiplicity}\n{geometry}\n$end\n\n"
        f"$rem\nJOBTYPE SP\nMETHOD {config.method}\nBASIS {config.basis}\n"
        f"UNRESTRICTED {unrestricted}\nSYM_IGNORE TRUE\n$end\n"
    )
    write(output / "geometry.xyz", atoms, format="xyz")
    log_path = output / "qchem.out"
    launcher_log = output / "qchem-launcher.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(config.nprocs)
    with launcher_log.open("w") as log:
        try:
            subprocess.run(
                [str(executable), "-nt", str(config.nprocs), "qchem.in", "qchem.out"],
                cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Q-Chem failed; inspect {launcher_log} and {log_path}") from exc
    try:
        text = log_path.read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError(f"Q-Chem did not produce output; inspect {launcher_log}") from exc
    if "Thank you very much for using Q-Chem" not in text:
        raise RuntimeError(f"Q-Chem did not report normal termination; inspect {log_path}")
    if ("SCF failed to converge" in text or "ERROR: alpha_min" in text
            or "Convergence criterion met" not in text):
        raise RuntimeError(f"Q-Chem did not report SCF convergence; inspect {log_path}")
    energies = re.findall(r"(?m)^\s*Total energy in the final basis set\s*=\s*(\S+)", text)
    if len(energies) != 1:
        raise RuntimeError(f"Q-Chem did not report one final energy; inspect {log_path}")
    try:
        energy = float(energies[0].replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise RuntimeError(f"Q-Chem reported an invalid energy; inspect {log_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"Q-Chem did not return a finite energy; inspect {log_path}")
    versions = set(re.findall(r"(?m)^\s*Q-Chem\s+(\d+(?:\.\d+)+)\s*,", text))
    if len(versions) != 1:
        raise RuntimeError(f"Q-Chem did not report one version; inspect {log_path}")
    return energy * Hartree, versions.pop()


def _run_espresso(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    assert config.espresso_pseudopotentials is not None
    assert config.espresso_vacuum is not None
    write(output / "geometry.xyz", atoms, format="xyz")
    atoms.center(vacuum=config.espresso_vacuum)
    atoms.pbc = True
    unpaired = config.multiplicity - 1
    atoms.set_initial_magnetic_moments([0.1 if unpaired else 0.0] * len(atoms))
    pseudo_dir = output / "pseudo"
    pseudo_dir.mkdir()
    pseudos = {}
    for symbol, filename in config.espresso_pseudopotentials.items():
        target = f"{symbol}.UPF"
        shutil.copyfile(filename, pseudo_dir / target)
        pseudos[symbol] = target
    system: dict[str, str | float | int | bool | None] = {
        "ecutwfc": config.espresso_ecutwfc, "ecutrho": config.espresso_ecutrho,
        "input_dft": "PBE", "tot_charge": config.charge, "occupations": "fixed",
        "nspin": 2 if unpaired else 1, "nosym": True,
    }
    if unpaired:
        system["tot_magnetization"] = unpaired
    write(output / "espresso.pwi", atoms, format="espresso-in", pseudopotentials=pseudos,
          input_data={"control": {"calculation": "scf", "pseudo_dir": "./pseudo",
                                  "outdir": "./scratch", "prefix": "calculation"},
                      "system": system, "electrons": {"conv_thr": 1e-8, "electron_maxstep": 100}},
          kpts=None)
    log_path = output / "espresso.pwo"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(config.nprocs)
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable), "-in", "espresso.pwi"], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Quantum ESPRESSO failed; inspect {log_path}") from exc
    text = log_path.read_text(errors="replace")
    if "JOB DONE." not in text:
        raise RuntimeError(f"Quantum ESPRESSO did not report normal termination; inspect {log_path}")
    if "convergence NOT achieved" in text or len(re.findall(r"convergence has been achieved in", text)) != 1:
        raise RuntimeError(f"Quantum ESPRESSO did not report SCF convergence; inspect {log_path}")
    if unpaired:
        moments = re.findall(r"(?m)^\s*total magnetization\s*=\s*(\S+)\s+Bohr mag/cell", text)
        try:
            moment = float(moments[-1]) if moments else float("nan")
        except ValueError as exc:
            raise RuntimeError(f"Quantum ESPRESSO reported an invalid spin projection; inspect {log_path}") from exc
        if not math.isfinite(moment) or not math.isclose(moment, unpaired, abs_tol=0.01):
            raise RuntimeError(f"Quantum ESPRESSO did not retain the requested spin projection; inspect {log_path}")
    energies = re.findall(r"(?m)^\s*!\s+total energy\s*=\s*(\S+)\s+Ry\s*$", text)
    if len(energies) != 1:
        raise RuntimeError(f"Quantum ESPRESSO did not report one total energy; inspect {log_path}")
    try:
        energy = float(energies[0].replace("D", "E"))
    except ValueError as exc:
        raise RuntimeError(f"Quantum ESPRESSO reported an invalid energy; inspect {log_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"Quantum ESPRESSO did not return a finite energy; inspect {log_path}")
    versions = re.findall(r"(?m)^\s*Program PWSCF\s+v\.?\s*(\S+)", text)
    if len(versions) != 1:
        raise RuntimeError(f"Quantum ESPRESSO did not report its version; inspect {log_path}")
    return energy * Rydberg, versions[0]


def _run_dftb(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    assert config.dftb_slako_dir is not None
    assert config.dftb_max_angular_momentum is not None
    write(output / "geometry.xyz", atoms, format="xyz")
    write(output / "geometry.gen", atoms, format="gen")
    slakos = output / "slakos"
    slakos.mkdir()
    angular = config.dftb_max_angular_momentum
    for first in angular:
        for second in angular:
            filename = f"{first}-{second}.skf"
            shutil.copyfile(Path(config.dftb_slako_dir) / filename, slakos / filename)
    shells = "\n".join(f'    {symbol} = "{value}"' for symbol, value in sorted(angular.items()))
    (output / "dftb_in.hsd").write_text(f"""\
Geometry = GenFormat {{
  <<< "geometry.gen"
}}
Hamiltonian = DFTB {{
  Scc = Yes
  SccTolerance = 1.0e-8
  MaxSccIterations = 200
  Charge = {config.charge}
  SlaterKosterFiles = Type2FileNames {{
    Prefix = "slakos/"
    Separator = "-"
    Suffix = ".skf"
  }}
  MaxAngularMomentum {{
{shells}
  }}
}}
ParserOptions {{
  ParserVersion = 12
}}
""")
    log_path = output / "dftb.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(config.nprocs)
    with log_path.open("w") as log:
        try:
            subprocess.run([str(executable)], cwd=output, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"DFTB+ failed; inspect {log_path}") from exc
    log_text = log_path.read_text(errors="replace")
    if "DFTB+ running times" not in log_text:
        raise RuntimeError(f"DFTB+ did not report normal completion; inspect {log_path}")
    detail_path = output / "detailed.out"
    try:
        detail = detail_path.read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError(f"DFTB+ did not produce detailed output; inspect {log_path}") from exc
    if ("SCC is NOT converged" in log_text or "SCC is NOT converged" in detail
            or len(re.findall(r"(?m)^\s*SCC converged\s*$", detail)) != 1):
        raise RuntimeError(f"DFTB+ did not report SCC convergence; inspect {log_path}")
    if "Total Energy:" not in log_text:
        raise RuntimeError(f"DFTB+ did not report a total energy; inspect {log_path}")
    energies = re.findall(r"(?m)^\s*Total Energy:\s*(\S+)\s+H\b", log_text)
    if len(energies) != 1:
        raise RuntimeError(f"DFTB+ did not report one total energy; inspect {log_path}")
    try:
        energy = float(energies[0].replace("D", "E"))
    except ValueError as exc:
        raise RuntimeError(f"DFTB+ reported an invalid energy; inspect {log_path}") from exc
    if not math.isfinite(energy):
        raise RuntimeError(f"DFTB+ did not return a finite energy; inspect {log_path}")
    versions = re.findall(r"(?m)^\s*\|?\s*DFTB\+\s+release\s+(\S+)", log_text)
    if len(versions) != 1:
        raise RuntimeError(f"DFTB+ did not report its version; inspect {log_path}")
    return energy * Hartree, versions[0]


def _run_vasp(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> _VaspResult:
    write(output / "geometry.xyz", atoms, format="xyz")
    (output / "vasp-input.json").write_text(json.dumps(_settings(config), indent=2) + "\n")
    worker = Path(__file__).resolve().with_name("_vasp_worker.py")
    worker_log = output / "vasp-worker.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(config.nprocs)
    with worker_log.open("w") as log:
        try:
            subprocess.run(
                [sys.executable, str(worker), str(output), str(executable)],
                cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"VASP worker failed; inspect {worker_log}") from exc
    return json.loads((output / "vasp-result.json").read_text())


def _run_cp2k(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    assert config.cp2k_vacuum is not None
    vacuum = float(config.cp2k_vacuum)
    positions = atoms.positions - atoms.positions.min(axis=0) + vacuum
    cell = np.ptp(atoms.positions, axis=0) + 2 * vacuum
    coordinates = "\n".join(
        f"      {symbol} {x:.16g} {y:.16g} {z:.16g}"
        for symbol, (x, y, z) in zip(atoms.get_chemical_symbols(), positions)
    )
    kinds = "\n".join(
        f"    &KIND {symbol}\n      BASIS_SET {config.basis}\n"
        f"      POTENTIAL {config.cp2k_potential}\n    &END KIND"
        for symbol in sorted(set(atoms.get_chemical_symbols()))
    )
    input_text = f"""\
&GLOBAL
  PROJECT calculation
  RUN_TYPE ENERGY
  PRINT_LEVEL MEDIUM
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME GTH_POTENTIALS
    CHARGE {config.charge}
    MULTIPLICITY {config.multiplicity}
    UKS {".TRUE." if config.multiplicity > 1 else ".FALSE."}
    &MGRID
      CUTOFF [Ry] {config.cp2k_cutoff}
    &END MGRID
    &QS
      METHOD GPW
    &END QS
    &POISSON
      PERIODIC NONE
      PSOLVER MT
    &END POISSON
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 100
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      ABC [angstrom] {cell[0]:.16g} {cell[1]:.16g} {cell[2]:.16g}
      PERIODIC NONE
    &END CELL
    &COORD
{coordinates}
    &END COORD
{kinds}
  &END SUBSYS
&END FORCE_EVAL
"""
    write(output / "geometry.xyz", atoms, format="xyz")
    (output / "cp2k.inp").write_text(input_text)
    log_path = output / "cp2k.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(config.nprocs)
    with log_path.open("w") as log:
        try:
            subprocess.run(
                [str(executable), "-i", "cp2k.inp"],
                cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"CP2K failed; inspect {log_path}") from exc
    log_text = log_path.read_text(errors="replace")
    if "PROGRAM ENDED AT" not in log_text:
        raise RuntimeError(f"CP2K did not report normal termination; inspect {log_path}")
    if "SCF run NOT converged" in log_text or len(re.findall(r"SCF run converged in", log_text)) != 1:
        raise RuntimeError(f"CP2K SCF did not report convergence; inspect {log_path}")
    energies = re.findall(
        r"(?m)^[ \t]*ENERGY\|[ \t]+Total FORCE_EVAL[ \t]*\([ \t]*QS[ \t]*\)"
        r"[ \t]+energy[ \t]+\[(?:a\.u\.|hartree)\]:?[ \t]+(\S+)",
        log_text,
    )
    if len(energies) != 1:
        raise RuntimeError(f"CP2K did not report one total energy; inspect {log_path}")
    try:
        energy_hartree = float(energies[0].replace("D", "E"))
    except ValueError as exc:
        raise RuntimeError(f"CP2K reported an invalid total energy; inspect {log_path}") from exc
    if not math.isfinite(energy_hartree):
        raise RuntimeError(f"CP2K did not return a finite energy; inspect {log_path}")
    versions = re.findall(r"(?m)^\s*CP2K\|\s+version string:\s*(\S.*?)\s*$", log_text)
    if len(versions) != 1:
        raise RuntimeError(f"CP2K did not report its version; inspect {log_path}")
    return energy_hartree * Hartree, versions[0]


def _run_xtb(atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path) -> tuple[float, str]:
    force_field = config.method.lower() == "gfn-ff"
    if force_field:
        write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    else:
        write(output / "geometry.xyz", atoms, format="xyz")
    log_path = output / "xtb.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(config.nprocs)
    method_args = ["--gfnff"] if force_field else ["--gfn", str(_XTB_METHODS[config.method.lower()])]
    command = [str(executable), "geometry.xyz", "--sp", *method_args, "--chrg", str(config.charge),
               "--uhf", str(config.multiplicity - 1), "--parallel", str(config.nprocs), "--norestart"]
    if not force_field:
        command.append("--json")
    with log_path.open("w") as log:
        try:
            subprocess.run(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"xTB failed; inspect {log_path}") from exc
    log_text = log_path.read_text(errors="replace")
    if "normal termination of xtb" not in log_text:
        raise RuntimeError(f"xTB did not report normal termination; inspect {log_path}")
    energies = re.findall(r"(?m)^\s*\|\s*TOTAL ENERGY\s+(\S+)\s+Eh\s*\|", log_text)
    if len(energies) != 1:
        raise RuntimeError(f"xTB did not report one total energy; inspect {log_path}")
    try:
        energy_hartree = float(energies[0].replace("D", "E"))
    except ValueError as exc:
        raise RuntimeError(f"xTB reported an invalid total energy; inspect {log_path}") from exc
    if not math.isfinite(energy_hartree):
        raise RuntimeError(f"xTB did not return a finite energy; inspect {log_path}")
    if force_field:
        if not re.search(r"(?m)^[ \t]*\|[ \t]*G F N - F F[ \t]*\|", log_text):
            raise RuntimeError(f"xTB did not report the GFN-FF method; inspect {log_path}")
        summaries = re.findall(r"(?m)^[ \t]*::[ \t]*total energy[ \t]+(\S+)[ \t]+Eh[ \t]*::", log_text)
        charges = re.findall(r"(?m)^[ \t]*::[ \t]*total charge[ \t]+(\S+)[ \t]+e[ \t]*::", log_text)
        versions = re.findall(r"(?m)^[ \t]*\*[ \t]*xtb version[ \t]+(\S+)", log_text)
        if len(summaries) != 1 or len(charges) != 1 or len(versions) != 1:
            raise RuntimeError(f"GFN-FF did not report one energy, charge, and xTB version; inspect {log_path}")
        try:
            summary_energy = float(summaries[0].replace("D", "E").replace("d", "e"))
            total_charge = float(charges[0].replace("D", "E").replace("d", "e"))
        except ValueError as exc:
            raise RuntimeError(f"GFN-FF reported invalid energy or charge; inspect {log_path}") from exc
        if (not math.isfinite(summary_energy)
                or not math.isclose(summary_energy, energy_hartree, rel_tol=0.0, abs_tol=1e-8)):
            raise RuntimeError(f"GFN-FF summary and final energies differ; inspect {log_path}")
        if not math.isfinite(total_charge) or not math.isclose(total_charge, config.charge, rel_tol=0.0, abs_tol=1e-6):
            raise RuntimeError(f"GFN-FF reported an unexpected charge; inspect {log_path}")
        return energy_hartree * Hartree, versions[0]
    result_path = output / "xtbout.json"
    try:
        result = json.loads(result_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read xTB JSON results; inspect {result_path}") from exc
    if not isinstance(result, dict):
        raise RuntimeError(f"Invalid xTB JSON results; inspect {result_path}")
    json_energy = result.get("total energy")
    energy_error = f"xTB JSON energy does not match the log; inspect {result_path}"
    if isinstance(json_energy, bool) or not isinstance(json_energy, (int, float)):
        raise RuntimeError(energy_error)
    try:
        json_energy = float(json_energy)
    except OverflowError as exc:
        raise RuntimeError(energy_error) from exc
    if not math.isfinite(json_energy) or not math.isclose(
        energy_hartree, json_energy, rel_tol=0.0, abs_tol=1e-6
    ):
        raise RuntimeError(energy_error)
    method = result.get("method")
    if not isinstance(method, str) or method.lower() != config.method.lower():
        raise RuntimeError(f"xTB reported an unexpected method; inspect {result_path}")
    engine_version = result.get("xtb version")
    if not isinstance(engine_version, str) or not engine_version.strip():
        raise RuntimeError(f"xTB did not report its version; inspect {result_path}")
    return energy_hartree * Hartree, engine_version


def _run_python_engine(
    atoms: Atoms, output: Path, config: SinglePointConfig, executable: Path
) -> _PythonEngineResult:
    engine = config.engine
    if engine in ("mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd"):
        geometry = Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
        write(output / "geometry.json", geometry, format="json")
    elif engine in ("adf", "mace_off", "torchani", "aimnet2", "aceff", "mlip", "ferminet", "amber") or config.dftd4_python is not None:
        write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
    else:
        write(output / "geometry.xyz", atoms, format="xyz")
    settings = _settings(config)
    if engine in ("mace_off", "mace_mp"):
        assert config.mace_model_path is not None
        settings["mace_model_path"] = str(Path(config.mace_model_path).resolve())
    if engine == "openmm":
        assert config.openmm_system_path is not None
        settings["openmm_system_path"] = str(Path(config.openmm_system_path).resolve())
    if engine == "uma":
        assert config.uma_model_path is not None
        settings["uma_model_path"] = str(Path(config.uma_model_path).resolve())
    if engine == "matgl":
        assert config.matgl_model_dir is not None
        settings["matgl_model_dir"] = str(Path(config.matgl_model_dir).resolve())
    if engine == "mattersim":
        assert config.mattersim_model_path is not None
        settings["mattersim_model_path"] = str(Path(config.mattersim_model_path).resolve())
    if engine == "orb":
        assert config.orb_model_path is not None
        settings["orb_model_path"] = str(Path(config.orb_model_path).resolve())
    if engine == "nequip":
        assert config.nequip_model_path is not None
        settings["nequip_model_path"] = str(Path(config.nequip_model_path).resolve())
    if engine == "deepmd":
        assert config.deepmd_model_path is not None
        settings["deepmd_model_path"] = str(Path(config.deepmd_model_path).resolve())
    if engine == "aimnet2":
        assert config.aimnet2_model_path is not None
        settings["aimnet2_model_path"] = str(Path(config.aimnet2_model_path).resolve())
    if engine == "aceff":
        assert config.aceff_model_path is not None
        settings["aceff_model_path"] = str(Path(config.aceff_model_path).resolve())
    if engine == "mlip":
        assert config.mlip_model_path is not None
        settings["mlip_model_path"] = str(Path(config.mlip_model_path).resolve())
    if engine == "amber":
        assert config.amber_topology_path is not None
        settings["amber_topology_path"] = str(Path(config.amber_topology_path).resolve())
    (output / f"{engine}-input.json").write_text(json.dumps(settings, indent=2) + "\n")
    worker = Path(__file__).resolve().with_name(f"_{engine}_worker.py")
    worker_log = output / f"{engine}-worker.log"
    env = os.environ.copy()
    if engine in ("gpaw", "mace_off", "torchani", "mace_mp", "chgnet", "uma", "matgl", "mattersim", "orb", "nequip", "deepmd", "aimnet2", "aceff", "mlip", "ferminet", "amber"):
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[name] = str(config.nprocs)
    if engine == "deepmd":
        env["DP_INTRA_OP_PARALLELISM_THREADS"] = str(config.nprocs)
        env["DP_INTER_OP_PARALLELISM_THREADS"] = "1"
    if engine in ("mlip", "ferminet"):
        env["JAX_PLATFORMS"] = "cpu"
    with worker_log.open("w") as log:
        try:
            subprocess.run(
                [str(executable), str(worker), str(output)],
                cwd=output,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            engine_name = {"psi4": "Psi4", "pyscf": "PySCF", "gpaw": "GPAW", "adf": "ADF", "mace_off": "MACE-OFF", "torchani": "TorchANI", "mace_mp": "MACE-MP", "chgnet": "CHGNet", "openmm": "OpenMM", "uma": "UMA", "matgl": "MatGL", "mattersim": "MatterSim", "matlantis": "Matlantis", "orb": "ORB", "nequip": "NequIP", "deepmd": "DeePMD-kit", "aimnet2": "AIMNet2", "aceff": "AceFF", "mlip": "MLIP", "ferminet": "FermiNet", "amber": "AMBER"}[engine]
            raise RuntimeError(f"{engine_name} worker failed; inspect {worker_log}") from exc
    result = json.loads((output / f"{engine}-result.json").read_text())
    model_sha256 = result.get("model_sha256") if engine in ("mace_off", "torchani", "mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "orb", "nequip", "deepmd", "aimnet2", "aceff", "mlip", "amber") else None
    if engine in ("mace_off", "torchani", "mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "orb", "nequip", "deepmd", "aimnet2", "aceff", "mlip", "amber") and (
        not isinstance(model_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", model_sha256)
    ):
        source = "System" if engine == "openmm" else "model"
        raise RuntimeError(f"{engine} did not report a valid {source} checksum; inspect {worker_log}")
    return {
        "energy_ev": result["energy_ev"],
        "ase_version": result["ase_version"],
        "engine_version": result[f"{engine}_version"],
        "model_sha256": model_sha256,
    }


def _run_dftd4(output: Path, config: SinglePointConfig) -> tuple[float, str, str]:
    assert config.dftd4_python is not None
    executable = shutil.which(config.dftd4_python)
    if executable is None:
        raise FileNotFoundError(f"DFT-D4 Python interpreter not found: {config.dftd4_python}")
    executable = str(Path(executable).absolute())
    settings = {"method": config.method.lower(), "charge": config.charge}
    (output / "dftd4-input.json").write_text(json.dumps(settings, indent=2) + "\n")
    worker = Path(__file__).resolve().with_name("_dftd4_worker.py")
    worker_log = output / "dftd4-worker.log"
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(config.nprocs)
    with worker_log.open("w") as log:
        try:
            subprocess.run([executable, str(worker), str(output)], cwd=output, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"DFT-D4 worker failed; inspect {worker_log}") from exc
    result_path = output / "dftd4-result.json"
    try:
        result = json.loads(result_path.read_text())
        energy = result["energy_ev"]
        engine_version = result["dftd4_version"]
        if (isinstance(energy, bool) or not isinstance(energy, (int, float))
                or not math.isfinite(energy) or not isinstance(engine_version, str)
                or not engine_version.strip()):
            raise ValueError("Invalid DFT-D4 result.")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"Invalid DFT-D4 result; inspect {worker_log}") from exc
    return float(energy), engine_version, executable


def run_single_point(
    atoms: Atoms, output_dir: str | Path, config: SinglePointConfig
) -> SinglePointResult:
    """Calculate an energy in eV; input atoms are not modified."""
    executable = _validate(atoms, config)
    output = Path(output_dir).resolve()
    if config.engine in ("nwchem", "dalton") and not re.fullmatch(r"[A-Za-z0-9_./-]+", str(output)):
        engine_name = "NWChem" if config.engine == "nwchem" else "Dalton"
        raise ValueError(f"{engine_name} output paths may contain only letters, digits, '/', '.', '_' and '-'.")
    output.mkdir(parents=True, exist_ok=False)
    work = atoms.copy()
    python_result = None
    xtb_version = None
    cp2k_version = None
    espresso_version = None
    dftb_version = None
    qchem_version = None
    lammps_version = None
    gamess_version = None
    abinit_version = None
    aims_version = None
    castep_version = None
    mopac_version = None
    openmolcas_version = None
    dalton_version = None
    cfour_version = None
    molpro_version = None
    terachem_version = None
    jaguar_version = None
    quantumatk_version = None
    siesta_version = None
    vasp_result = None
    gromacs_result = None
    lightaimd_result = None
    if config.engine == "lightaimd":
        assert config.lightaimd_basis_path is not None
        lightaimd_result = run_lightaimd(work, output, executable, config.lightaimd_basis_path, config.charge)
        energy = lightaimd_result[0]
        log = output / "lightaimd.log"
    elif config.engine == "gromacs":
        assert config.gromacs_tpr_path is not None
        gromacs_result = run_gromacs(work, output, executable, config.gromacs_tpr_path, config.nprocs)
        energy = gromacs_result[0]
        log = output / "gromacs-mdrun.log"
    elif config.engine == "molpro":
        energy, molpro_version = _run_molpro(work, output, config, executable)
        log = output / "calculation.out"
    elif config.engine == "terachem":
        energy, terachem_version = run_terachem(work, output, executable, config.charge)
        log = output / "terachem.log"
    elif config.engine == "jaguar":
        energy, jaguar_version = run_jaguar(work, output, executable, config.charge)
        log = output / "calculation.out"
    elif config.engine == "quantumatk":
        energy, quantumatk_version = run_quantumatk(work, output, executable)
        log = output / "quantumatk-worker.log"
    elif config.engine == "siesta":
        energy, siesta_version = _run_siesta(work, output, config, executable)
        log = output / "siesta.log"
    elif config.engine == "cfour":
        energy, cfour_version = _run_cfour(work, output, config, executable)
        log = output / "cfour.log"
    elif config.engine == "dalton":
        energy, dalton_version = _run_dalton(work, output, config, executable)
        log = output / "calculation.out"
    elif config.engine == "openmolcas":
        energy, openmolcas_version = _run_openmolcas(work, output, config, executable)
        log = output / "openmolcas.log"
    elif config.engine == "mopac":
        energy, mopac_version = _run_mopac(work, output, config, executable)
        log = output / "calculation.out"
    elif config.engine == "castep":
        energy, castep_version = _run_castep(work, output, config, executable)
        log = output / "calculation.castep"
    elif config.engine == "aims":
        energy, aims_version = _run_aims(work, output, config, executable)
        log = output / "aims.out"
    elif config.engine == "abinit":
        energy, abinit_version = _run_abinit(work, output, config, executable)
        log = output / "abinit.abo"
    elif config.engine == "gamess_us":
        energy, gamess_version = _run_gamess_us(work, output, config, executable)
        log = output / "gamess.log"
    elif config.engine == "turbomole":
        energy = _run_turbomole(work, output, config, executable)
        log = output / "dscf.log"
    elif config.engine == "lammps":
        energy, lammps_version = _run_lammps(work, output, config, executable)
        log = output / "lammps.log"
    elif config.engine == "qchem":
        energy, qchem_version = _run_qchem(work, output, config, executable)
        log = output / "qchem.out"
    elif config.engine == "espresso":
        energy, espresso_version = _run_espresso(work, output, config, executable)
        log = output / "espresso.pwo"
    elif config.engine == "dftb":
        energy, dftb_version = _run_dftb(work, output, config, executable)
        log = output / "dftb.log"
    elif config.engine == "vasp":
        vasp_result = _run_vasp(work, output, config, executable)
        energy = float(vasp_result["energy_ev"])
        log = output / "OUTCAR"
    elif config.engine == "cp2k":
        energy, cp2k_version = _run_cp2k(work, output, config, executable)
        log = output / "cp2k.log"
    elif config.engine == "xtb":
        energy, xtb_version = _run_xtb(work, output, config, executable)
        log = output / "xtb.log"
    elif config.engine in ("psi4", "pyscf", "gpaw", "adf", "mace_off", "torchani", "mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd", "aimnet2", "aceff", "mlip", "ferminet", "amber"):
        python_result = _run_python_engine(work, output, config, executable)
        energy = float(python_result["energy_ev"])
        log = output / {"psi4": "calculation.dat", "pyscf": "pyscf.log", "gpaw": "gpaw.log", "adf": "adf-worker.log", "mace_off": "mace_off-worker.log", "torchani": "torchani-worker.log", "mace_mp": "mace_mp-worker.log", "chgnet": "chgnet-worker.log", "openmm": "openmm-worker.log", "uma": "uma-worker.log", "matgl": "matgl-worker.log", "mattersim": "mattersim-worker.log", "matlantis": "matlantis-worker.log", "orb": "orb-worker.log", "nequip": "nequip-worker.log", "deepmd": "deepmd-worker.log", "aimnet2": "aimnet2-worker.log", "aceff": "aceff-worker.log", "mlip": "mlip-worker.log", "ferminet": "ferminet-worker.log", "amber": "amber-worker.log"}[config.engine]
    else:
        if config.engine == "gaussian":
            calc = Gaussian(
                label="calculation",
                directory=str(output),
                command=f"{shlex.quote(str(executable))} < calculation.com > calculation.log",
                method=config.method,
                basis=config.basis,
                charge=config.charge,
                mult=config.multiplicity,
                nprocshared=config.nprocs,
            )
            log = output / "calculation.log"
            termination = "Normal termination of Gaussian"
        elif config.engine == "orca":
            calc = ORCA(
                profile=OrcaProfile(command=shlex.quote(str(executable))),
                directory=output,
                charge=config.charge,
                mult=config.multiplicity,
                orcasimpleinput=f"{config.method} {config.basis}",
                orcablocks=f"%pal nprocs {config.nprocs} end",
            )
            log = output / "orca.out"
            termination = "ORCA TERMINATED NORMALLY"
        else:
            method = config.method.upper()
            if method == "HF":
                theory = {"theory": "scf", "scf": {
                    "nopen": config.multiplicity - 1,
                    "uhf" if config.multiplicity > 1 else "rhf": None,
                }}
            else:
                dft: dict[str, int | None] = {"mult": config.multiplicity}
                if config.multiplicity > 1:
                    dft["odft"] = None
                theory = {"theory": "dft", "xc": method.lower(), "dft": dft}
            calc = NWChem(
                label="calculation",
                directory=str(output),
                command=f"{shlex.quote(str(executable))} calculation.nwi > calculation.nwo",
                basis=config.basis,
                charge=config.charge,
                **theory,
            )
            log = output / "calculation.nwo"
            termination = "Total times  cpu:"
        work.calc = calc
        energy = float(work.get_potential_energy())
        log_text = log.read_text(errors="replace")
        if termination not in log_text:
            raise RuntimeError(f"{config.engine} did not report normal termination; inspect {log}")
    if not math.isfinite(energy):
        raise RuntimeError(f"{config.engine} did not return a finite energy; inspect {log}")
    if config.engine not in ("psi4", "pyscf", "gpaw", "adf", "terachem", "jaguar", "quantumatk", "mace_off", "torchani", "mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd", "aimnet2", "aceff", "mlip", "lightaimd", "ferminet", "amber", "xtb", "cp2k", "vasp", "espresso", "dftb", "qchem", "lammps", "turbomole", "gamess_us", "abinit", "aims", "castep", "mopac", "openmolcas", "dalton", "cfour", "siesta", "molpro", "gromacs"):
        if config.dftd4_python is not None:
            write(output / "geometry.xyz", atoms, format="xyz", fmt="% .17g")
        else:
            write(output / "geometry.xyz", atoms, format="xyz")
    base_energy = energy
    dftd4_result = None
    if config.dftd4_python is not None:
        dftd4_result = _run_dftd4(output, config)
        energy += dftd4_result[0]
        if not math.isfinite(energy):
            raise RuntimeError("The DFT-D4 corrected energy is not finite.")
    metadata = output / "metadata.json"
    metadata_data = {
        "energy_ev": energy,
        "settings": _settings(config),
        "resolved_executable": str(executable),
        "ase_version": python_result["ase_version"] if python_result is not None else version("ase"),
    }
    if lightaimd_result is not None:
        metadata_data["lightaimd_basis_sha256"] = lightaimd_result[1]
        metadata_data["lightaimd_executable_sha256"] = lightaimd_result[2]
    if dftd4_result is not None:
        metadata_data["base_energy_ev"] = base_energy
        metadata_data["dftd4_energy_ev"] = dftd4_result[0]
        metadata_data["dftd4_version"] = dftd4_result[1]
        metadata_data["dftd4_resolved_python"] = dftd4_result[2]
    if python_result is not None:
        metadata_data[f"{config.engine}_version"] = python_result["engine_version"]
        if config.engine == "adf":
            metadata_data["adf_energy_reference"] = "neutral_spherical_atomic_fragments"
        if config.engine == "ferminet":
            metadata_data["ferminet_estimator"] = "last_training_batch"
        if config.engine == "matlantis":
            metadata_data["matlantis_calc_mode"] = "PBE"
        if config.engine in ("mace_off", "mace_mp"):
            metadata_data["mace_model_sha256"] = python_result["model_sha256"]
        if config.engine == "torchani":
            metadata_data["torchani_model_sha256"] = python_result["model_sha256"]
        if config.engine == "chgnet":
            metadata_data["chgnet_model"] = "0.3.0"
            metadata_data["chgnet_model_sha256"] = python_result["model_sha256"]
        if config.engine == "openmm":
            metadata_data["openmm_system_sha256"] = python_result["model_sha256"]
        if config.engine == "amber":
            metadata_data["amber_topology_sha256"] = python_result["model_sha256"]
        if config.engine == "uma":
            metadata_data["uma_model_sha256"] = python_result["model_sha256"]
        if config.engine == "matgl":
            metadata_data["matgl_model_sha256"] = python_result["model_sha256"]
        if config.engine == "mattersim":
            metadata_data["mattersim_model_sha256"] = python_result["model_sha256"]
        if config.engine == "orb":
            metadata_data["orb_model_sha256"] = python_result["model_sha256"]
        if config.engine == "nequip":
            metadata_data["nequip_model_sha256"] = python_result["model_sha256"]
        if config.engine == "deepmd":
            metadata_data["deepmd_model_sha256"] = python_result["model_sha256"]
        if config.engine == "aimnet2":
            metadata_data["aimnet2_model_sha256"] = python_result["model_sha256"]
        if config.engine == "aceff":
            metadata_data["aceff_model_sha256"] = python_result["model_sha256"]
        if config.engine == "mlip":
            metadata_data["mlip_model_sha256"] = python_result["model_sha256"]
    if xtb_version is not None:
        metadata_data["xtb_version"] = xtb_version
    if cp2k_version is not None:
        metadata_data["cp2k_version"] = cp2k_version
    if espresso_version is not None:
        metadata_data["espresso_version"] = espresso_version
    if dftb_version is not None:
        metadata_data["dftb_version"] = dftb_version
    if qchem_version is not None:
        metadata_data["qchem_version"] = qchem_version
    if lammps_version is not None:
        metadata_data["lammps_version"] = lammps_version
    if gamess_version is not None:
        metadata_data["gamess_us_version"] = gamess_version
    if abinit_version is not None:
        metadata_data["abinit_version"] = abinit_version
    if aims_version is not None:
        metadata_data["aims_version"] = aims_version
    if castep_version is not None:
        metadata_data["castep_version"] = castep_version
    if mopac_version is not None:
        metadata_data["mopac_version"] = mopac_version
        metadata_data["mopac_energy_quantity"] = "heat_of_formation"
    if openmolcas_version is not None:
        metadata_data["openmolcas_version"] = openmolcas_version
    if dalton_version is not None:
        metadata_data["dalton_version"] = dalton_version
    if cfour_version is not None:
        metadata_data["cfour_version"] = cfour_version
    if molpro_version is not None:
        metadata_data["molpro_version"] = molpro_version
    if terachem_version is not None:
        metadata_data["terachem_version"] = terachem_version
    if jaguar_version is not None:
        metadata_data["jaguar_version"] = jaguar_version
    if quantumatk_version is not None:
        metadata_data["quantumatk_version"] = quantumatk_version
    if gromacs_result is not None:
        metadata_data["gromacs_version"] = gromacs_result[1]
        metadata_data["gromacs_tpr_sha256"] = gromacs_result[2]
    if siesta_version is not None:
        metadata_data["siesta_version"] = siesta_version
    if vasp_result is not None:
        metadata_data["vasp_version"] = vasp_result["vasp_version"]
        metadata_data["vasp_pseudopotentials"] = vasp_result["pseudopotentials"]
        metadata_data["vasp_valence_electrons"] = vasp_result["valence_electrons"]
    metadata.write_text(json.dumps(metadata_data, indent=2, allow_nan=False) + "\n")
    return SinglePointResult(energy, output, metadata)
