"""Command-line entry point for single-point calculations."""

from __future__ import annotations

import argparse
import sys
from subprocess import CalledProcessError

from ase.calculators.calculator import CalculatorError

from .single_point import SinglePointConfig, read_geometry, run_single_point


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a single-point calculation.")
    parser.add_argument("--geometry", required=True, help="Single geometry in an ASE-supported format")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--engine", required=True, choices=("gaussian", "orca", "nwchem", "psi4", "pyscf", "xtb", "cp2k", "vasp", "gpaw", "espresso", "dftb", "qchem", "lammps", "turbomole", "gamess_us", "abinit", "aims", "castep", "mopac", "openmolcas", "dalton", "cfour", "siesta", "adf", "terachem", "jaguar", "quantumatk", "mace_off", "torchani", "mace_mp", "chgnet", "openmm", "uma", "matgl", "mattersim", "matlantis", "orb", "nequip", "deepmd", "aimnet2", "aceff", "mlip", "lightaimd", "ferminet", "molpro", "gromacs", "amber"))
    parser.add_argument("--executable", required=True, help="Engine executable, or Python interpreter for Python-based engines including AMBER")
    parser.add_argument("--method", required=True, help="Engine-specific method, e.g. B3LYP")
    parser.add_argument("--basis", required=True, help="Engine-specific basis, e.g. def2-SVP")
    parser.add_argument("--charge", required=True, type=int)
    parser.add_argument("--multiplicity", required=True, type=int)
    parser.add_argument("--nprocs", type=int, default=1)
    parser.add_argument("--cp2k-vacuum", type=float, help="CP2K vacuum padding in Angstrom on each side")
    parser.add_argument("--cp2k-cutoff", type=float, help="CP2K plane-wave cutoff in Ry")
    parser.add_argument("--cp2k-potential", help="CP2K pseudopotential name for every element")
    parser.add_argument("--vasp-vacuum", type=float, help="VASP vacuum padding in Angstrom on each side")
    parser.add_argument("--vasp-cutoff", type=float, help="VASP plane-wave cutoff in eV")
    parser.add_argument("--vasp-setups", choices=("minimal", "recommended"), help="ASE VASP pseudopotential setup")
    parser.add_argument("--gpaw-vacuum", type=float, help="GPAW vacuum padding in Angstrom on each side")
    parser.add_argument("--gpaw-grid-spacing", type=float, help="GPAW real-space grid spacing in Angstrom")
    parser.add_argument("--espresso-vacuum", type=float, help="Quantum ESPRESSO vacuum padding in Angstrom")
    parser.add_argument("--espresso-ecutwfc", type=float, help="Quantum ESPRESSO wavefunction cutoff in Ry")
    parser.add_argument("--espresso-ecutrho", type=float, help="Quantum ESPRESSO charge-density cutoff in Ry")
    parser.add_argument("--espresso-pseudopotential", nargs=2, action="append", metavar=("ELEMENT", "UPF"),
                        help="Element and UPF path; repeat once for each element")
    parser.add_argument("--dftb-slako-dir", help="Directory containing DFTB+ ELEMENT-ELEMENT.skf files")
    parser.add_argument("--dftb-angular-momentum", nargs=2, action="append", metavar=("ELEMENT", "SHELL"),
                        help="Maximum angular momentum (s, p, d, or f) for each element")
    parser.add_argument("--lammps-epsilon", type=float, help="Lennard-Jones well depth in eV")
    parser.add_argument("--lammps-sigma", type=float, help="Lennard-Jones zero-crossing distance in Angstrom")
    parser.add_argument("--lammps-cutoff", type=float, help="Lennard-Jones cutoff distance in Angstrom")
    parser.add_argument("--abinit-vacuum", type=float, help="ABINIT vacuum padding in Angstrom on each side")
    parser.add_argument("--abinit-cutoff", type=float, help="ABINIT plane-wave cutoff in Hartree")
    parser.add_argument("--abinit-pseudopotential", nargs=2, action="append", metavar=("ELEMENT", "PSP8"),
                        help="Element and PSP8 path; repeat once for each element")
    parser.add_argument("--aims-species-dir", help="FHI-aims species_defaults directory")
    parser.add_argument("--castep-vacuum", type=float, help="CASTEP vacuum padding in Angstrom on each side")
    parser.add_argument("--castep-cutoff", type=float, help="CASTEP plane-wave cutoff in eV")
    parser.add_argument("--cfour-genbas", help="Path to CFOUR GENBAS basis library")
    parser.add_argument("--siesta-vacuum", type=float, help="SIESTA vacuum padding in Angstrom on each side")
    parser.add_argument("--siesta-mesh-cutoff", type=float, help="SIESTA real-space mesh cutoff in Ry")
    parser.add_argument("--siesta-pseudopotential", nargs=2, action="append", metavar=("ELEMENT", "PSML"),
                        help="Element and PSML path; repeat once for each element")
    parser.add_argument("--mace-model-path", help="Path to a trusted local MACE checkpoint")
    parser.add_argument("--mace-device", choices=("cpu", "cuda"), help="MACE inference device (default: cpu)")
    parser.add_argument("--torchani-device", choices=("cpu", "cuda"), help="TorchANI inference device (default: cpu)")
    parser.add_argument("--chgnet-device", choices=("cpu", "cuda"), help="CHGNet inference device (default: cpu)")
    parser.add_argument("--openmm-system-path", help="Path to a serialized OpenMM System XML")
    parser.add_argument("--openmm-platform", choices=("CPU", "Reference", "CUDA", "OpenCL"),
                        help="OpenMM platform (default: CPU)")
    parser.add_argument("--gromacs-tpr-path", help="Path to a prepared GROMACS TPR topology")
    parser.add_argument("--amber-topology-path", help="Path to a prepared AMBER prmtop")
    parser.add_argument("--uma-model-path", help="Path to a trusted local FAIR-Chem UMA or eSEN checkpoint")
    parser.add_argument("--uma-task", choices=("omol", "omat", "oc20", "oc22", "oc25", "odac", "omc"),
                        help="UMA task matching the application and checkpoint")
    parser.add_argument("--uma-device", choices=("cpu", "cuda"), help="UMA inference device (default: cpu)")
    parser.add_argument("--dftd4-python", help="Python interpreter with ASE and dftd4; enables DFT-D4 correction")
    parser.add_argument("--matgl-model-dir", help="Path to a trusted local MatGL M3GNet potential directory")
    parser.add_argument("--matgl-device", choices=("cpu", "cuda"), help="MatGL inference device (default: cpu)")
    parser.add_argument("--mattersim-model-path", help="Path to a trusted local MatterSim checkpoint")
    parser.add_argument("--mattersim-device", choices=("cpu", "cuda"), help="MatterSim inference device (default: cpu)")
    parser.add_argument("--matlantis-model-version", help="Explicit Matlantis PFP model version, e.g. v8.0.0")
    parser.add_argument("--matlantis-allow-remote", action="store_true", help="Allow geometry to be sent to Matlantis")
    parser.add_argument("--orb-model-path", help="Path to a trusted local ORB checkpoint")
    parser.add_argument("--orb-device", choices=("cpu", "cuda"), help="ORB inference device (default: cpu)")
    parser.add_argument("--nequip-model-path", help="Path to a trusted local compiled NequIP model")
    parser.add_argument("--nequip-device", choices=("cpu", "cuda"), help="NequIP inference device (default: cpu)")
    parser.add_argument("--nequip-energy-units-to-ev", type=float, help="eV per model energy unit")
    parser.add_argument("--nequip-length-units-to-angstrom", type=float, help="Angstrom per model length unit")
    parser.add_argument("--nequip-species-map", nargs=2, action="append", metavar=("ELEMENT", "TYPE"),
                        help="Map each input element to its model type; default assumes identical names")
    parser.add_argument("--deepmd-model-path", help="Path to a trusted local DeePMD-kit model")
    parser.add_argument("--aimnet2-model-path", help="Path to an official local AIMNet2 wB97M-D3 model")
    parser.add_argument("--aimnet2-device", choices=("cpu", "cuda"), help="AIMNet2 inference device (default: cpu)")
    parser.add_argument("--aceff-model-path", help="Path to the official local AceFF-2.0 checkpoint")
    parser.add_argument("--aceff-device", choices=("cpu", "cuda"), help="AceFF inference device (default: cpu)")
    parser.add_argument("--mlip-model-path", help="Path to a local InstaDeep MLIP ViSNet zip archive")
    parser.add_argument("--lightaimd-basis-path", help="Path to an STO-3G Basis Set Exchange JSON file")
    parser.add_argument("--ferminet-iterations", type=int, help="FermiNet training iterations")
    parser.add_argument("--ferminet-batch-size", type=int, help="FermiNet Monte Carlo walker batch size")
    parser.add_argument("--ferminet-pretrain-iterations", type=int, help="FermiNet HF pretraining iterations (0 disables)")
    args = parser.parse_args(argv)
    try:
        pseudos = args.espresso_pseudopotential
        if pseudos is not None and len(dict(pseudos)) != len(pseudos):
            raise ValueError("Specify each Quantum ESPRESSO element only once.")
        abinit_pseudos = args.abinit_pseudopotential
        if abinit_pseudos is not None and len(dict(abinit_pseudos)) != len(abinit_pseudos):
            raise ValueError("Specify each ABINIT element only once.")
        angular = args.dftb_angular_momentum
        if angular is not None and len(dict(angular)) != len(angular):
            raise ValueError("Specify each DFTB+ element only once.")
        siesta_pseudos = args.siesta_pseudopotential
        if siesta_pseudos is not None and len(dict(siesta_pseudos)) != len(siesta_pseudos):
            raise ValueError("Specify each SIESTA element only once.")
        nequip_mapping = args.nequip_species_map
        if nequip_mapping is not None and len(dict(nequip_mapping)) != len(nequip_mapping):
            raise ValueError("Specify each NequIP element only once.")
        config = SinglePointConfig(
            args.engine, args.method, args.basis, args.charge,
            args.multiplicity, args.executable, args.nprocs,
            cp2k_vacuum=args.cp2k_vacuum, cp2k_cutoff=args.cp2k_cutoff,
            cp2k_potential=args.cp2k_potential,
            vasp_vacuum=args.vasp_vacuum, vasp_cutoff=args.vasp_cutoff,
            vasp_setups=args.vasp_setups,
            gpaw_vacuum=args.gpaw_vacuum, gpaw_grid_spacing=args.gpaw_grid_spacing,
            espresso_vacuum=args.espresso_vacuum, espresso_ecutwfc=args.espresso_ecutwfc,
            espresso_ecutrho=args.espresso_ecutrho,
            espresso_pseudopotentials=dict(pseudos) if pseudos is not None else None,
            dftb_slako_dir=args.dftb_slako_dir,
            dftb_max_angular_momentum=dict(angular) if angular is not None else None,
            lammps_epsilon=args.lammps_epsilon, lammps_sigma=args.lammps_sigma,
            lammps_cutoff=args.lammps_cutoff,
            abinit_vacuum=args.abinit_vacuum, abinit_cutoff=args.abinit_cutoff,
            abinit_pseudopotentials=dict(abinit_pseudos) if abinit_pseudos is not None else None,
            aims_species_dir=args.aims_species_dir,
            castep_vacuum=args.castep_vacuum, castep_cutoff=args.castep_cutoff,
            cfour_genbas=args.cfour_genbas,
            siesta_vacuum=args.siesta_vacuum, siesta_mesh_cutoff=args.siesta_mesh_cutoff,
            siesta_pseudopotentials=dict(siesta_pseudos) if siesta_pseudos is not None else None,
            mace_model_path=args.mace_model_path, mace_device=args.mace_device,
            torchani_device=args.torchani_device,
            chgnet_device=args.chgnet_device,
            openmm_system_path=args.openmm_system_path, openmm_platform=args.openmm_platform,
            gromacs_tpr_path=args.gromacs_tpr_path,
            amber_topology_path=args.amber_topology_path,
            uma_model_path=args.uma_model_path, uma_task=args.uma_task, uma_device=args.uma_device,
            dftd4_python=args.dftd4_python,
            matgl_model_dir=args.matgl_model_dir, matgl_device=args.matgl_device,
            mattersim_model_path=args.mattersim_model_path, mattersim_device=args.mattersim_device,
            matlantis_model_version=args.matlantis_model_version, matlantis_allow_remote=args.matlantis_allow_remote,
            orb_model_path=args.orb_model_path, orb_device=args.orb_device,
            nequip_model_path=args.nequip_model_path, nequip_device=args.nequip_device,
            nequip_energy_units_to_ev=args.nequip_energy_units_to_ev,
            nequip_length_units_to_angstrom=args.nequip_length_units_to_angstrom,
            nequip_species_map=dict(nequip_mapping) if nequip_mapping is not None else None,
            deepmd_model_path=args.deepmd_model_path,
            aimnet2_model_path=args.aimnet2_model_path, aimnet2_device=args.aimnet2_device,
            aceff_model_path=args.aceff_model_path, aceff_device=args.aceff_device,
            mlip_model_path=args.mlip_model_path,
            lightaimd_basis_path=args.lightaimd_basis_path,
            ferminet_iterations=args.ferminet_iterations, ferminet_batch_size=args.ferminet_batch_size,
            ferminet_pretrain_iterations=args.ferminet_pretrain_iterations,
        )
        result = run_single_point(read_geometry(args.geometry), args.output, config)
    except (ValueError, OSError, RuntimeError, CalculatorError, CalledProcessError) as exc:
        print(f"ase-single-point: {exc}", file=sys.stderr)
        return 1
    label = "ADF fragment-referenced energy" if args.engine == "adf" else "Energy"
    print(f"{label}: {result.energy_ev:.12g} eV\nOutput: {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
