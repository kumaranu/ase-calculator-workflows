# ASE Calculator Workflows

A standalone Python API and CLI for **single-point energies** using ASE
geometries. The electronic-structure engines are Gaussian, ORCA, NWChem, Psi4,
PySCF, xTB, CP2K, VASP, GPAW, Quantum ESPRESSO, DFTB+, Q-Chem,
Turbomole, GAMESS-US, ABINIT, FHI-aims, CASTEP, MOPAC, OpenMolcas, Dalton, CFOUR, SIESTA, SCM ADF, PetaChem TeraChem, Schrödinger Jaguar, Synopsys QuantumATK, Molpro, LightAIMD, and FermiNet.
MACE-OFF23, TorchANI's ANI-2x, AIMNet2, and AceFF provide machine-learned molecular potentials;
MACE-MP, CHGNet, MatGL/M3GNet, MatterSim, ORB, and Matlantis PFP provide machine-learned materials potentials. FAIR-Chem
UMA and eSEN provide machine-learned potentials for molecules and materials. OpenMM,
AMBER, and experimental GROMACS support evaluate user-parameterized molecular mechanics systems. NequIP, DeePMD-kit, and InstaDeep MLIP ViSNet
run user-supplied machine-learned potentials. LAMMPS
supports a classical Lennard-Jones model for single-element atomic clusters.
An optional DFT-D4 dispersion correction is available for selected
electronic-structure calculations.
This is separate from the docking website and can be integrated later. Other
calculators and workflows are not yet implemented.

**Research use only; not scientifically validated.** These calculations do
not optimize structures or compute binding energies, free energies, or
frequencies. Select an appropriate method, parameters, and geometry; for
electronic-structure calculations also select a basis, charge, and
multiplicity and verify SCF convergence. Check the output independently.
Different methods and engines need not produce comparable
energies. ASE reports energies in eV and coordinates in Angstrom.

## Installation

Python 3.10 or later:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

Install and configure the desired engine separately, including any required
licenses, environment variables, runtime libraries, and scratch space. No
engine is included. Gaussian, ORCA, NWChem, xTB, CP2K, VASP, Quantum ESPRESSO,
DFTB+, Q-Chem, LAMMPS, and GROMACS require their executable path or name on PATH. GFN-xTB calculations require xTB with `--json`; GFN0-xTB may require its
parameter directory in `XTBPATH`. For Psi4, PySCF, or GPAW, supply the path to a
Python interpreter with ASE and the chosen engine installed; for Psi4 this
is not the Psi4 command-line executable. MACE-OFF and MACE-MP require a Python
interpreter with ASE and `mace-torch` installed and a separate local model
checkpoint. TorchANI requires an interpreter with ASE, PyTorch, and `torchani`.
CHGNet requires an interpreter with `chgnet` and ASE installed. UMA and eSEN
require `fairchem-core` and ASE, plus a local compatible checkpoint. MatGL requires an
interpreter with MatGL and ASE, plus a local M3GNet potential. MatterSim requires
Python 3.12 or 3.13 with MatterSim 1.2.5 and ASE, plus a local checkpoint. ORB
requires Python 3.12 or later with `orb-models==0.7.0`, ASE, and a local
checkpoint. NequIP requires
an interpreter with NequIP 0.19.3 through 0.19.x and ASE, plus a compatible
compiled model. DeePMD-kit requires an interpreter with DeePMD-kit 3.2.1
through 3.2.x, ASE, a compatible backend, and a local model. AIMNet2 requires
Python 3.11 or later with `aimnet` 0.2.6 through 0.2.x and ASE, and an
official local model.
AceFF requires `acellera-tensornet==2.0.0`, ASE, and the official AceFF-2.0
checkpoint in a separate Python environment.
InstaDeep MLIP requires Python 3.11 through 3.13, `mlip==0.2.6`, ASE,
and a local MLIP ViSNet zip archive in a separate environment. OpenMM
requires an interpreter with `openmm` and ASE installed, plus a serialized
OpenMM System. AMBER requires an interpreter with AmberTools `sander`,
ParmEd, and ASE, plus a prepared AMBER topology.
LightAIMD requires its executable and a local Basis Set Exchange STO-3G JSON file.
FermiNet requires a separate Python environment with FermiNet and ASE installed.
TeraChem requires a licensed installation, its configured environment and an
available compatible NVIDIA GPU.
Jaguar requires a licensed installation and a configured local job-control environment.
QuantumATK requires a licensed installation and its configured `atkpython` launcher.
ADF requires a licensed AMS installation and a Python interpreter with SCM
PLAMS and ASE, with the AMS environment configured.
Matlantis requires subscription access and a Python environment with its
`pfp_api_client` and ASE; it is a remote service.
Tests normally use simulated engines.
GitHub Actions runs these tests on Python 3.10 through 3.14; tests requiring
installed calculator engines are skipped in CI.
To also run the small integration tests:

```bash
ASE_WORKFLOWS_PSI4_PYTHON=/path/to/psi4-env/bin/python python -m pytest
ASE_WORKFLOWS_PYSCF_PYTHON=/path/to/pyscf-env/bin/python python -m pytest
ASE_WORKFLOWS_GPAW_PYTHON=/path/to/gpaw-env/bin/python python -m pytest
ASE_WORKFLOWS_GAUSSIAN_EXECUTABLE=/path/to/g16 python -m pytest
ASE_WORKFLOWS_ORCA_EXECUTABLE=/path/to/orca python -m pytest
ASE_WORKFLOWS_NWCHEM_EXECUTABLE=/path/to/nwchem python -m pytest
ASE_WORKFLOWS_XTB_EXECUTABLE=/path/to/xtb python -m pytest
CP2K_DATA_DIR=/path/to/cp2k/data ASE_WORKFLOWS_CP2K_EXECUTABLE=/path/to/cp2k.psmp python -m pytest
VASP_PP_PATH=/path/to/vasp/potentials ASE_WORKFLOWS_VASP_EXECUTABLE=/path/to/vasp_std python -m pytest
ASE_WORKFLOWS_ESPRESSO_EXECUTABLE=/path/to/pw.x ASE_WORKFLOWS_ESPRESSO_PSEUDOS=/path/to/upfs python -m pytest
ASE_WORKFLOWS_DFTB_EXECUTABLE=/path/to/dftb+ ASE_WORKFLOWS_DFTB_SLAKO_DIR=/path/to/mio-1-1 python -m pytest
ASE_WORKFLOWS_QCHEM_EXECUTABLE=/path/to/qchem python -m pytest
ASE_WORKFLOWS_TURBOMOLE_DEFINE=/path/to/define python -m pytest
ASE_WORKFLOWS_GAMESS_US_EXECUTABLE=/path/to/rungms python -m pytest
ASE_WORKFLOWS_ABINIT_EXECUTABLE=/path/to/abinit ASE_WORKFLOWS_ABINIT_PSEUDOS=/path/to/psp8-files python -m pytest
ASE_WORKFLOWS_AIMS_EXECUTABLE=/path/to/aims.x ASE_WORKFLOWS_AIMS_SPECIES_DIR=/path/to/species_defaults/light python -m pytest
ASE_WORKFLOWS_CASTEP_EXECUTABLE=/path/to/castep.serial python -m pytest
ASE_WORKFLOWS_MOPAC_EXECUTABLE=/path/to/mopac python -m pytest
ASE_WORKFLOWS_OPENMOLCAS_EXECUTABLE=/path/to/pymolcas python -m pytest
ASE_WORKFLOWS_DALTON_EXECUTABLE=/path/to/dalton python -m pytest
ASE_WORKFLOWS_CFOUR_EXECUTABLE=/path/to/xcfour ASE_WORKFLOWS_CFOUR_GENBAS=/path/to/GENBAS python -m pytest
ASE_WORKFLOWS_MOLPRO_EXECUTABLE=/path/to/molpro python -m pytest
ASE_WORKFLOWS_TERACHEM_EXECUTABLE=/path/to/terachem python -m pytest tests/test_terachem.py
ASE_WORKFLOWS_JAGUAR_EXECUTABLE=/path/to/jaguar python -m pytest tests/test_jaguar.py
ASE_WORKFLOWS_QUANTUMATK_PYTHON=/path/to/atkpython python -m pytest tests/test_quantumatk.py
ASE_WORKFLOWS_SIESTA_EXECUTABLE=/path/to/siesta ASE_WORKFLOWS_SIESTA_PSEUDOS=/path/to/psml-files python -m pytest
ASE_WORKFLOWS_MACE_PYTHON=/path/to/mace-env/bin/python ASE_WORKFLOWS_MACE_OFF_MODEL=/path/to/MACE-OFF23_small.model python -m pytest
ASE_WORKFLOWS_MACE_PYTHON=/path/to/mace-env/bin/python ASE_WORKFLOWS_MACE_MP_MODEL=/path/to/mace-mp.model python -m pytest
ASE_WORKFLOWS_CHGNET_PYTHON=/path/to/chgnet-env/bin/python python -m pytest
ASE_WORKFLOWS_UMA_PYTHON=/path/to/uma-env/bin/python ASE_WORKFLOWS_UMA_MODEL=/path/to/uma.pt python -m pytest
ASE_WORKFLOWS_ESEN_PYTHON=/path/to/fairchem-env/bin/python ASE_WORKFLOWS_ESEN_MODEL=/path/to/esen_sm_conserving_all.pt python -m pytest
ASE_WORKFLOWS_LIGHTAIMD_EXECUTABLE=/path/to/lightaimd ASE_WORKFLOWS_LIGHTAIMD_BASIS=/path/to/sto-3g.json python -m pytest
ASE_WORKFLOWS_FERMINET_PYTHON=/path/to/ferminet-env/bin/python python -m pytest
ASE_WORKFLOWS_ADF_PYTHON=/path/to/ams-python python -m pytest tests/test_adf.py
ASE_WORKFLOWS_MATGL_PYTHON=/path/to/matgl-env/bin/python ASE_WORKFLOWS_MATGL_MODEL=/path/to/matgl-model python -m pytest
ASE_WORKFLOWS_MATTERSIM_PYTHON=/path/to/mattersim-env/bin/python ASE_WORKFLOWS_MATTERSIM_MODEL=/path/to/mattersim.pth python -m pytest
ASE_WORKFLOWS_ORB_PYTHON=/path/to/orb-env/bin/python ASE_WORKFLOWS_ORB_MODEL=/path/to/orb-v3.ckpt python -m pytest
ASE_WORKFLOWS_NEQUIP_PYTHON=/path/to/nequip-env/bin/python ASE_WORKFLOWS_NEQUIP_MODEL=/path/to/silicon.nequip.pt2 python -m pytest
ASE_WORKFLOWS_DEEPMD_PYTHON=/path/to/deepmd-env/bin/python ASE_WORKFLOWS_DEEPMD_MODEL=/path/to/water.pth python -m pytest
ASE_WORKFLOWS_AIMNET2_PYTHON=/path/to/aimnet-env/bin/python ASE_WORKFLOWS_AIMNET2_MODEL=/path/to/aimnet2_wb97m_d3_0.pt python -m pytest
ASE_WORKFLOWS_ACEFF_PYTHON=/path/to/aceff-env/bin/python ASE_WORKFLOWS_ACEFF_MODEL=/path/to/aceff_v2.0.ckpt python -m pytest
ASE_WORKFLOWS_MLIP_PYTHON=/path/to/mlip-env/bin/python python -m pytest
ASE_WORKFLOWS_DFTD4_PYTHON=/path/to/env-with-pyscf-and-dftd4/bin/python python -m pytest
ASE_WORKFLOWS_OPENMM_PYTHON=/path/to/openmm-env/bin/python python -m pytest
ASE_WORKFLOWS_TORCHANI_PYTHON=/path/to/torchani-env/bin/python python -m pytest
ASE_WORKFLOWS_LAMMPS_EXECUTABLE=/path/to/lmp python -m pytest
ASE_WORKFLOWS_GROMACS_EXECUTABLE=/path/to/gmx python -m pytest
AMBERHOME=/path/to/amber ASE_WORKFLOWS_AMBER_PYTHON=/path/to/amber/bin/python python -m pytest
```

For the Quantum ESPRESSO integration tests, the UPF directory must contain
`H.UPF` and `O.UPF`.
The NequIP integration tests require a CPU-compiled model accepting silicon
with model type `Si`; tests compare inference against the direct ASE calculator.
The DeePMD-kit integration tests require a compatible model with `H` and `O`
types and compare inference against its ASE calculator.
The DFTB+ integration tests require a compatible Slater-Koster set containing
H-H, H-O, O-H, and O-O parameters, such as mio-1-1.
The ABINIT tests require compatible scalar-relativistic PBE PSP8 files named
`H.psp8` and `O.psp8` in the supplied directory.
The FHI-aims tests require species defaults for H and O.
The SIESTA tests require suitable PBE `H.psml` and `O.psml` files in the
supplied directory.

The optional engine tests include charged and open-shell examples and compare
HF/STO-3G energies across the HF-capable engines for H, H2, and water. Supply
any engine-specific data paths and runtime settings required by your installation.
If NWChem requires `NWCHEM_BASIS_LIBRARY`, its directory path must end in `/`.

## Command line

```bash
ase-single-point --geometry water.xyz --output water-orca \
  --engine orca --executable /path/to/orca --method B3LYP --basis def2-SVP \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-gaussian \
  --engine gaussian --executable /path/to/g16 --method B3LYP --basis 6-31G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-nwchem \
  --engine nwchem --executable /path/to/nwchem --method PBE --basis 6-31G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-psi4 \
  --engine psi4 --executable /path/to/psi4-env/bin/python \
  --method B3LYP --basis 6-31G --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-pyscf \
  --engine pyscf --executable /path/to/pyscf-env/bin/python \
  --method PBE --basis 6-31G --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-xtb \
  --engine xtb --executable /path/to/xtb --method GFN2-xTB --basis none \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-gfnff \
  --engine xtb --executable /path/to/xtb --method GFN-FF --basis none \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-cp2k \
  --engine cp2k --executable /path/to/cp2k.psmp --method PBE \
  --basis DZVP-MOLOPT-SR-GTH --cp2k-potential GTH-PBE \
  --cp2k-vacuum 6 --cp2k-cutoff 400 --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-vasp \
  --engine vasp --executable /path/to/vasp_std --method PBE --basis plane-wave \
  --vasp-vacuum 8 --vasp-cutoff 500 --vasp-setups recommended \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-gpaw \
  --engine gpaw --executable /path/to/gpaw-env/bin/python --method PBE --basis grid \
  --gpaw-vacuum 8 --gpaw-grid-spacing 0.2 --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-espresso \
  --engine espresso --executable /path/to/pw.x --method PBE --basis plane-wave \
  --espresso-vacuum 8 --espresso-ecutwfc 60 --espresso-ecutrho 480 \
  --espresso-pseudopotential H /path/to/H.UPF \
  --espresso-pseudopotential O /path/to/O.UPF \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-dftb \
  --engine dftb --executable /path/to/dftb+ --method SCC-DFTB --basis slater-koster \
  --dftb-slako-dir /path/to/mio-1-1 \
  --dftb-angular-momentum H s --dftb-angular-momentum O p \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-qchem \
  --engine qchem --executable /path/to/qchem --method B3LYP --basis 6-31G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-turbomole \
  --engine turbomole --executable /path/to/define --method PBE --basis def2-SVP \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-gamess \
  --engine gamess_us --executable /path/to/rungms --method B3LYP --basis 6-31G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-abinit \
  --engine abinit --executable /path/to/abinit --method PBE --basis plane-wave \
  --abinit-vacuum 6 --abinit-cutoff 25 \
  --abinit-pseudopotential H /path/to/H.psp8 \
  --abinit-pseudopotential O /path/to/O.psp8 \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-aims \
  --engine aims --executable /path/to/aims.x --method PBE --basis numeric \
  --aims-species-dir /path/to/species_defaults/light \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-castep \
  --engine castep --executable /path/to/castep.serial --method PBE --basis plane-wave \
  --castep-vacuum 6 --castep-cutoff 500 \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-mopac \
  --engine mopac --executable /path/to/mopac --method PM7 --basis none \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-openmolcas \
  --engine openmolcas --executable /path/to/pymolcas --method HF --basis STO-3G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-dalton \
  --engine dalton --executable /path/to/dalton --method HF --basis STO-3G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-cfour \
  --engine cfour --executable /path/to/xcfour --method CCSD --basis PVDZ \
  --cfour-genbas /path/to/GENBAS --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-molpro \
  --engine molpro --executable /path/to/molpro --method HF --basis STO-3G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-terachem \
  --engine terachem --executable /path/to/terachem --method HF --basis STO-3G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-jaguar \
  --engine jaguar --executable /path/to/jaguar --method HF --basis STO-3G \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-quantumatk \
  --engine quantumatk --executable /path/to/atkpython --method PBE --basis DZP \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-siesta \
  --engine siesta --executable /path/to/siesta --method PBE --basis DZP \
  --siesta-vacuum 6 --siesta-mesh-cutoff 100 \
  --siesta-pseudopotential H /path/to/H.psml \
  --siesta-pseudopotential O /path/to/O.psml \
  --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-mace \
  --engine mace_off --executable /path/to/mace-env/bin/python \
  --method MACE-OFF23 --basis none --charge 0 --multiplicity 1 \
  --mace-model-path /path/to/MACE-OFF23_small.model --nprocs 1

ase-single-point --geometry water.xyz --output water-ani \
  --engine torchani --executable /path/to/torchani-env/bin/python \
  --method ANI-2x --basis none --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry crystal.cif --output crystal-mace \
  --engine mace_mp --executable /path/to/mace-env/bin/python \
  --method MACE-MP --basis none --charge 0 --multiplicity 1 \
  --mace-model-path /path/to/mace-mp.model --nprocs 1

ase-single-point --geometry crystal.cif --output crystal-chgnet \
  --engine chgnet --executable /path/to/chgnet-env/bin/python \
  --method CHGNet --basis none --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry crystal.cif --output crystal-matgl \
  --engine matgl --executable /path/to/matgl-env/bin/python \
  --method M3GNet --basis none --charge 0 --multiplicity 1 \
  --matgl-model-dir /path/to/matgl-model --nprocs 1

ase-single-point --geometry crystal.cif --output crystal-mattersim \
  --engine mattersim --executable /path/to/mattersim-env/bin/python \
  --method MatterSim --basis none --charge 0 --multiplicity 1 \
  --mattersim-model-path /path/to/mattersim-v1.0.0-1M.pth --nprocs 1

ase-single-point --geometry crystal.cif --output crystal-orb \
  --engine orb --executable /path/to/orb-env/bin/python \
  --method orb-v3-conservative-inf-omat --basis none --charge 0 --multiplicity 1 \
  --orb-model-path /path/to/orb-v3-conservative-inf-omat.ckpt --nprocs 1

ase-single-point --geometry crystal.cif --output crystal-nequip \
  --engine nequip --executable /path/to/nequip-env/bin/python \
  --method NequIP --basis none --charge 0 --multiplicity 1 \
  --nequip-model-path /path/to/model.nequip.pt2 \
  --nequip-energy-units-to-ev 1 --nequip-length-units-to-angstrom 1 --nprocs 1

ase-single-point --geometry water.xyz --output water-deepmd \
  --engine deepmd --executable /path/to/deepmd-env/bin/python \
  --method DeePMD --basis none --charge 0 --multiplicity 1 \
  --deepmd-model-path /path/to/water-model.pth --nprocs 1

ase-single-point --geometry water.xyz --output water-aimnet2 \
  --engine aimnet2 --executable /path/to/aimnet-env/bin/python \
  --method AIMNet2 --basis none --charge 0 --multiplicity 1 \
  --aimnet2-model-path /path/to/aimnet2_wb97m_d3_0.pt --nprocs 1

ase-single-point --geometry methane.xyz --output methane-aceff \
  --engine aceff --executable /path/to/aceff-env/bin/python \
  --method AceFF-2.0 --basis none --charge 0 --multiplicity 1 \
  --aceff-model-path /path/to/aceff_v2.0.ckpt --nprocs 1

ase-single-point --geometry water.xyz --output water-mlip \
  --engine mlip --executable /path/to/mlip-env/bin/python \
  --method ViSNet --basis none --charge 0 --multiplicity 1 \
  --mlip-model-path /path/to/visnet.zip --nprocs 1

ase-single-point --geometry water.xyz --output water-uma \
  --engine uma --executable /path/to/uma-env/bin/python \
  --method UMA --basis none --charge 0 --multiplicity 1 \
  --uma-model-path /path/to/uma.pt --uma-task omol --nprocs 1

ase-single-point --geometry water.xyz --output water-esen \
  --engine uma --executable /path/to/fairchem-env/bin/python \
  --method eSEN --basis none --charge 0 --multiplicity 1 \
  --uma-model-path /path/to/esen_sm_conserving_all.pt --uma-task omol --nprocs 1

ase-single-point --geometry water.xyz --output water-lightaimd \
  --engine lightaimd --executable /path/to/lightaimd \
  --method HF --basis STO-3G --charge 0 --multiplicity 1 \
  --lightaimd-basis-path /path/to/sto-3g.json --nprocs 1

ase-single-point --geometry water.xyz --output water-ferminet \
  --engine ferminet --executable /path/to/ferminet-env/bin/python \
  --method FermiNet --basis sto-3g --charge 0 --multiplicity 1 \
  --ferminet-iterations 10000 --ferminet-batch-size 256 \
  --ferminet-pretrain-iterations 1000

ase-single-point --geometry water.xyz --output water-adf \
  --engine adf --executable /path/to/ams-python \
  --method PBE --basis TZP --charge 0 --multiplicity 1 --nprocs 1

ase-single-point --geometry crystal.extxyz --output crystal-matlantis \
  --engine matlantis --executable /path/to/matlantis-python \
  --method PFP --basis none --charge 0 --multiplicity 1 \
  --matlantis-model-version v8.0.0 --matlantis-allow-remote

ase-single-point --geometry prepared.pdb --output openmm-energy \
  --engine openmm --executable /path/to/openmm-env/bin/python \
  --method OpenMM --basis none --charge 0 --multiplicity 1 \
  --openmm-system-path system.xml --nprocs 1

ase-single-point --geometry argon.xyz --output argon-lammps \
  --engine lammps --executable /path/to/lmp --method LJ --basis none \
  --lammps-epsilon 0.0103 --lammps-sigma 3.4 --lammps-cutoff 8.5 \
  --charge 0 --multiplicity 1 --nprocs 1
```

Input must have exactly one geometry, explicit atoms including hydrogens, and
finite coordinates. Inputs must be nonperiodic except for MACE-MP, CHGNet,
OpenMM, UMA, MatGL, MatterSim, Matlantis, ORB, NequIP, and DeePMD-kit.
The method and basis must each be a single
engine-specific token; arbitrary engine input blocks are not supported. For
electronic-structure engines, charge is the total integer charge and
multiplicity is 2S+1. Basic electron-count consistency is checked, not the
physical state or chemistry.
NWChem currently supports HF, PBE, and B3LYP and requires `--nprocs 1`.
Its output path may contain only ASCII letters, digits, `/`, `.`, `_`, and
`-`. Open-shell calculations use unrestricted HF or spin-polarized DFT.

Q-Chem requires a separately licensed and configured installation, including
its scratch environment. This workflow supports HF, PBE, and B3LYP with a
Q-Chem built-in basis set. It uses a restricted reference for singlets and
an unrestricted reference for higher multiplicities; unrestricted calculations
can have spin contamination. Initial atomic charges and magnetic moments
are ignored. `nprocs` controls Q-Chem's OpenMP threads; MPI is not launched.
The workflow requests a single-point calculation and sets `SYM_IGNORE`;
other numerical settings use Q-Chem defaults and local configuration. Use
Q-Chem directly for custom basis sets, other methods, or additional settings.

Turbomole requires a separately licensed and configured installation. Set
`TURBODIR` and make its programs and scripts available on `PATH`; pass the path
to `define` as the executable, with `dscf` in the same directory. This workflow
uses ASE's `define` input generation and serial `dscf`, and supports HF, PBE,
and B3LYP with a Turbomole basis-library name. It supports singlets and
doublets, using restricted and unrestricted references respectively; the
unrestricted calculation can have spin contamination. It disables parallel
settings and requires `nprocs=1`. Initial atomic charges and magnetic moments
are ignored. Numerical settings use ASE's Turbomole defaults and the local
installation. Use Turbomole directly for other methods and settings.

GAMESS-US requires a separately installed and site-configured `rungms` launcher,
including its scratch directories and any required runtime settings. The
launcher must accept `rungms INPUT.inp` and default to one process; this
workflow supports only `nprocs=1`. It supports HF, PBE, and B3LYP with the
built-in STO-3G, 3-21G, or 6-31G basis. Singlets use a restricted reference
and higher multiplicities an unrestricted reference, which may have spin
contamination. Initial atomic charges and magnetic moments are ignored.
Molecules use C1 symmetry; other numerical settings use GAMESS-US defaults.
Each run uses a distinct job name to reduce scratch-file collisions; configure
and clean scratch according to your local launcher. Use GAMESS-US directly for
other basis sets, methods, or numerical settings.

ABINIT uses PBE and a plane-wave basis with a separate norm-conserving PSP8
pseudopotential for each element. Supply scalar-relativistic PBE potentials
without spin-orbit projectors, vacuum padding in Angstrom on each side, and a
plane-wave cutoff in Hartree. The workflow checks the PSP8 header, element
and valence-electron consistency, not the complete file, its quality, or its
compatibility with PBE. Select and cite suitable pseudopotentials and converge
the cell size and cutoff; example values are not universally sufficient.

The molecule is translated into a periodic orthorhombic supercell with
Gamma-point sampling. Periodic-image interactions remain, and charged cells
have a compensating background; no finite-size, dipole, or charge correction
is applied. Only spin-unpolarized singlets and `nprocs=1` are supported.
Initial atomic charges and magnetic moments are ignored. Symmetry is disabled,
occupations are fixed, `toldfe` is 1e-8 Hartree, and at most 100 SCF steps are
used; other numerical settings use ABINIT defaults. Use ABINIT directly for
spin-polarized calculations, other settings, or other pseudopotential formats.

FHI-aims requires a separately installed executable and a `species_defaults`
directory containing `01_H_default`, `08_O_default`, and the corresponding
files for all other elements used. The supplied files set the numerical
atom-centered basis and integration grids. Choose and converge these settings
for the system; the example `light` directory is not universally sufficient.
The workflow checks species names and nuclear charges, but does not validate
the basis or numerical settings. Supply trusted standard species files.

This workflow supports PBE, atomic ZORA scalar relativity, integer occupations,
and isolated neutral singlets only; use `--basis numeric` and `nprocs=1`.
It ignores initial atomic charges, magnetic moments, velocities, and cell.
The SCF limit is 100 iterations; other numerical settings use FHI-aims and
the species-file defaults. It reports the uncorrected total energy in eV.
Use FHI-aims directly for charged or spin-polarized systems, other methods,
or additional numerical settings.

CASTEP requires a separately installed and licensed serial executable with
the C19 on-the-fly pseudopotential set (CASTEP 19 or newer). This workflow
uses PBE, C19 ultrasoft pseudopotentials, fixed occupations, and a plane-wave
basis for neutral non-spin-polarized singlets only; use `nprocs=1`.
It translates the molecule into a periodic orthorhombic supercell with
Gamma-point sampling. Supply vacuum padding in Angstrom on each side and a
cutoff in eV. Periodic-image interactions remain; no dipole correction is
applied. Converge cell size and cutoff, and check pseudopotential suitability;
the example values are not generally sufficient. Initial atomic charges,
magnetic moments, velocities, and cell are ignored.

The SCF limit is 100 cycles, with energy tolerance 1e-5 eV per atom over
three cycles; other settings use CASTEP defaults. The output check requires
the energy range over the last three iterations, calculated from the
reported energy changes, to meet this threshold, and rejects CASTEP's
SCF-failure marker. It reports the uncorrected final energy in eV.
Inspect the CASTEP output independently, especially for other convergence
criteria. Use CASTEP directly for other spin states or numerical settings.

MOPAC requires a separately installed MOPAC 22 or newer executable. This
workflow supports the PM7, PM6, PM3, and AM1 semiempirical models; use
`--basis none` and `nprocs=1`. It runs a single SCF calculation on the supplied
geometry for charged or neutral singlets (RHF) and doublets (UHF).
Doublets can have spin contamination. Initial atomic charges, magnetic moments,
velocities, and cell are ignored; other numerical settings use MOPAC defaults.
Element parameter availability and suitability depend on the chosen model.

For MOPAC, `energy_ev` is the **final heat of formation** from MOPAC,
converted from kcal/mol to eV per molecule, consistent with ASE for MOPAC
22 and newer. It is not MOPAC's total electronic energy and should not be
compared directly to the total energies reported by other engines. Inspect
the MOPAC output independently, and use MOPAC directly for other methods,
spin states, or numerical settings.

OpenMolcas requires a separately installed and configured `pymolcas` launcher,
including its basis-set library. This workflow supports HF, PBE, and B3LYP
with STO-3G, 3-21G, or 6-31G bases for isolated charged or neutral singlets
with a positive electron count; use `nprocs=1`. Basis availability depends on
the elements. It disables symmetry and runs at most 100 SCF iterations; other
settings, including occupations, use OpenMolcas defaults. Initial atomic
charges, magnetic moments, velocities, and cell are ignored. It reports the
final SCF or KS-DFT energy in eV. CASSCF, other spin states, and other methods
are not implemented; use OpenMolcas directly for those calculations.

The launcher is invoked with `-ign` to ignore resource files. The workflow
uses the run's `scratch/` directory, keeps it after completion, and restricts
the calculation to one process and thread. Other required OpenMolcas environment
variables and runtime dependencies must be configured separately. Inspect the
engine output and convergence independently.

Dalton requires a separately installed `dalton` launcher and basis library;
MPI builds also need their MPI launcher on PATH. This workflow supports HF,
PBE, and B3LYP with STO-3G, 3-21G, or 6-31G bases for isolated charged or
neutral singlets with a positive electron count; use `nprocs=1`. Basis
availability depends on the elements. It disables symmetry and uses Dalton's
default SCF and numerical settings. Initial atomic charges, magnetic moments,
velocities, and cell are ignored. The reported energy is the final HF or DFT
energy in eV. Dalton's functional definitions and numerical grids may differ
from other engines; inspect the original output independently. CASSCF, other
methods, and other spin states are not implemented.

The Dalton launcher is invoked with one process and thread. Its scratch files
are retained in `scratch/` inside the output directory. Since Dalton launchers
may not quote paths safely, the resolved output and executable paths may contain
only letters, digits, `/`, `.`, `_`, and `-` (no spaces). Inherited custom
Dalton launcher, process-count, and output-file settings are ignored.

[TeraChem](https://www.petachem.com/products.html) requires a licensed
installation, its basis library, a compatible NVIDIA GPU and the environment
configured as described in the [user guide](https://www.petachem.com/doc/userguide.pdf).
This initial adapter supports only RHF/STO-3G for nonperiodic, unconstrained
singlets containing H through Ne, with positive even electron count.
Initial atomic charges, magnetic moments, velocities and cell are ignored.
It requests double precision, an SCF DIIS threshold of 1e-6 and one GPU.
`--nprocs 1` is required as a placeholder, not a GPU selector. The first
visible GPU is used; set `CUDA_VISIBLE_DEVICES` before running to control
visibility on shared systems. BLAS and OpenMP thread variables are set to one,
but that is not a guarantee of total CPU usage.

The adapter checks the reported method, electron count, SCF iteration error,
final energy and completion marker. Its parser is based on the user guide's
v1.9 output format and may reject other versions. It has only been tested
with a simulated executable, not licensed TeraChem. Inspect the output and
verify convergence independently.

[Jaguar](https://www.schrodinger.com/platform/products/jaguar/) requires a licensed
installation, basis library, and configured Schrödinger environment. This initial
adapter supports RHF/STO-3G single points for nonperiodic, unconstrained
singlets containing H through Ne, with a positive even electron count within
the basis capacity. Initial atomic charges, magnetic moments, velocities and
cell are ignored. It requests one process and specifies `-HOST localhost`;
ensure the installation's job-control configuration actually runs localhost
jobs locally before submitting sensitive geometries. OpenMP and BLAS thread
settings are set to one but do not guarantee total CPU usage.

The parser checks reported settings, the default printed SCF energy and density
criteria (at most 5e-5 Hartree and 1e-4, respectively), iteration values,
final energy and completion. It recognizes output in the publicly available
Jaguar 13.3 format and may reject other versions, including formats without
printed criteria. The parser was checked against public output, but execution
has only been tested with a simulated launcher, not licensed Jaguar. Inspect
the original output and independently verify convergence.

[QuantumATK](https://www.synopsys.com/silicon/quantumatk.html) requires a licensed
installation and a configured `atkpython`. This initial adapter runs molecular
LCAO PBE single points with QuantumATK's `GGABasis` double-zeta polarized
bases for H, C, and O. It accepts nonperiodic, unconstrained, neutral singlets
with even electron count and `nprocs=1`; atomic charges, magnetic moments,
velocities and cell are ignored. It uses QuantumATK's other default numerical
settings and pseudopotentials, which may depend on the release. OpenMP and
BLAS thread variables are set to one but do not guarantee total CPU usage.

The worker checks `isConverged()` before evaluating `TotalEnergy` in eV.
Inspect its log for the calculation settings, and verify convergence and the
energy reference before comparison with other methods. Only simulated
QuantumATK API tests have been run; a licensed execution is not yet verified.

Molpro requires a separately installed and licensed `molpro` launcher and
basis library. This initial adapter supports RHF (`--method HF`) with STO-3G,
3-21G, 6-31G, cc-pVDZ, or cc-pVTZ for nonperiodic, unconstrained, charged or
neutral singlets containing H through Ar, with a positive electron count and
`--nprocs 1`. Availability of a basis depends on its elements. It disables
symmetry and reorientation; other numerical settings use Molpro defaults.
Initial atomic charges, magnetic moments, velocities, and cell are ignored.

The workflow checks the electron count and reported RHF iteration data,
including the printed density and energy thresholds, the final energy, and
completion marker. Iteration energies are printed at limited precision;
inspect the output and convergence independently. The launcher uses the
output directory for scratch and wavefunction files and ignores inherited
`MOLPRO_OPTIONS`; configure licensing and Molpro's other runtime requirements
separately. The parser was checked against a public Molpro 2012 output, but
the adapter has not been tested with a licensed installation. Other methods,
open-shell states, and parallel runs are not implemented.

CFOUR requires a separately installed and licensed `xcfour` executable and
its `GENBAS` basis library. Supply the library with `--cfour-genbas`; it is
copied into the output directory and must contain the selected basis for each
element. This workflow supports HF, MP2, CCSD, and CCSD(T), using STO-3G,
3-21G, 6-31G, PVDZ (cc-pVDZ), or PVTZ (cc-pVTZ) for charged or neutral
singlets with a positive electron count and `nprocs=1`. It uses RHF orbitals,
all-electron correlation, the VCC coupled-cluster program, Cartesian
coordinates, and no symmetry. Other numerical settings use CFOUR defaults.
Initial atomic charges, magnetic moments, velocities, and cell are ignored.
The final total electronic energy is reported in eV. Inspect the output,
convergence, basis suitability, and license requirements independently.
Other methods, spin states, frozen-core calculations, and parallel runs are
not implemented.

SIESTA requires a separately installed executable and one user-supplied PSML
pseudopotential per element. The workflow supports PBE, `SZ`, `DZ`, or `DZP`
atomic-orbital bases, neutral non-spin-polarized singlets, and `nprocs=1`.
It checks each PSML element and integral valence, but not pseudopotential
quality or compatibility: select suitable PBE pseudopotentials and check their
licenses and applicability. SIESTA 5.4.2 has been tested. The input geometry
must be nonperiodic, but SIESTA itself uses a periodic supercell, so results
include periodic-image interactions. Supply positive vacuum padding in
Angstrom per side and a positive real-space mesh cutoff in Ry; converge both
and check basis quality for the system. The example values are illustrative,
not universal. The workflow uses Gamma-point sampling, a 1 K electronic
temperature, and at most 100 SCF iterations, with other numerical settings at
SIESTA defaults. Initial atomic charges, magnetic moments, velocities, and
cell are ignored. The reported quantity is SIESTA's final total energy in eV,
as printed in the log. Inspect convergence and output independently.

MACE-OFF23 is a machine-learned, short-range potential for neutral,
closed-shell organic systems, not a quantum-chemistry calculation. Install
`mace-torch` and ASE in the Python environment passed as `--executable`.
Obtain a [MACE-OFF23 checkpoint](https://github.com/ACEsuit/mace-off)
separately and supply its local path with `--mace-model-path`; this workflow
never downloads a model. The MACE-OFF23
weights are distributed under the
[Academic Software License](https://github.com/gabor1/ASL) and do not permit
commercial use. Review and comply with the applicable license before obtaining
or using them; the code and model weights have different licenses.

Use only a **trusted** checkpoint: loading a model can execute code. The
workflow cannot verify that a supplied checkpoint is actually MACE-OFF23.
The MACE library integration was smoke-tested with a synthetic checkpoint
using Python 3.12, `mace-torch` 0.3.17, and PyTorch 2.9.1; the pretrained
MACE-OFF23 weights were not tested. Compatibility depends on these packages'
versions.
It accepts nonperiodic neutral singlets with H, C, N, O, F, P, S, Cl, Br,
and I; support for an element does not establish accuracy for every geometry.
Use `--method MACE-OFF23 --basis none`; basis is a required placeholder. CPU
and float64 inference are used by default; `--mace-device cuda` selects CUDA.
`--nprocs` sets PyTorch intra-op and BLAS/OpenMP thread counts. Initial atomic charges, magnetic
moments, velocities, and cell are ignored. Predictions may be unreliable for
out-of-distribution systems and omit explicit long-range electrostatics.
Check results against suitable references. Only energies are exposed here;
forces, optimization, periodic input, charged systems, and open-shell
systems are not implemented.

MACE-MP is a short-range machine-learned potential trained on materials, not
an electronic-structure calculation. Install `mace-torch` and ASE in the Python
environment passed as `--executable`, and obtain a
[MACE-MP checkpoint](https://github.com/ACEsuit/mace-mp) separately. Supply
its local path with `--mace-model-path`; this workflow does not download it.
MACE-MP-0 and MACE-MPA-0 weights are MIT licensed, but other MACE models can
have different licenses. Verify the license and use only a **trusted**
checkpoint: loading it can execute code. The workflow cannot verify its identity.
The CPU integration was tested with MACE-MP-0 small, `mace-torch` 0.3.17,
and PyTorch 2.9.1; compatibility depends on package versions.

Use `--method MACE-MP --basis none --charge 0 --multiplicity 1`; these basis,
charge, and multiplicity values are required placeholders, not electronic
state controls. Periodic, partially periodic, and nonperiodic structures are
accepted; periodic cell vectors must be finite and linearly independent. The
input cell and periodic boundaries are preserved. Initial charges, magnetic
moments, velocities, and constraints are not used; constrained inputs are
rejected. CPU and float64 inference are the defaults; `--mace-device cuda`
selects CUDA, and `--nprocs` sets PyTorch and BLAS/OpenMP thread counts.
Supported elements depend on the checkpoint. Predictions can be unreliable
outside its training domain; validate against appropriate references. Only
energy is exposed, not forces, stress, or optimization.

CHGNet is a short-range machine-learned materials potential trained on
Materials Project trajectories, not an electronic-structure calculation.
Install `chgnet` and ASE in the Python environment passed as `--executable`.
The workflow explicitly loads the pretrained CHGNet 0.3.0 model packaged
with CHGNet; it does not download model weights.
CPU integration was tested with CHGNet 0.4.2 and PyTorch 2.9.1.

Use `--method CHGNet --basis none --charge 0 --multiplicity 1`. The basis,
charge, and multiplicity values are required placeholders, not electronic
state controls. Only fully periodic, unconstrained crystals with finite,
linearly independent cell vectors are supported. Initial charges, magnetic
moments, velocities, and other atomic properties are ignored. Although CHGNet
predicts magnetic moments, this workflow exposes energy only, not magnetic
moments, forces, stress, or optimization. Isolated atoms in the model's
neighbor graph cause an error. CPU is the default; `--chgnet-device cuda`
selects CUDA, and `--nprocs` sets PyTorch and BLAS/OpenMP thread counts.
CHGNet uses float32 internally. Predictions can be unreliable outside the
training domain; validate against appropriate references.

AceFF-2.0 is a molecular machine-learned potential, not an electronic-structure
calculation. Install `acellera-tensornet==2.0.0` and ASE in the Python
environment passed as `--executable`. Obtain the official
[AceFF-2.0 checkpoint](https://huggingface.co/Acellera/AceFF-2.0) separately
and supply it via `--aceff-model-path`. The workflow does not download the
checkpoint and rejects files whose SHA-256 does not match the official model.
The model loader deserializes checkpoints, so use only trusted files.

Use `--method AceFF-2.0 --basis none` and the molecule's integer `--charge`
between -2 and 2. This integration accepts only singlets with an even electron
count, nonperiodic unconstrained geometries, at most 30 atoms, and elements
H, B, C, N, O, F, Si, P, S, Cl, Br, and I. The 30-atom limit follows the
training data rather than a model architecture limit. Basis is a placeholder;
charge is passed to the model, while other input metadata, initial charges,
magnetic moments, tags, and velocities are ignored. The model was trained
on small drug-like molecules; validate predictions against appropriate
references, particularly for systems outside the training domain. Atomic
reference energies are included (`remove_ref_energy=False`), unlike the
upstream calculator's default. CPU is the default; `--aceff-device cuda`
selects CUDA and `--nprocs` sets PyTorch and BLAS/OpenMP thread counts. CPU
testing used TensorNet 2.0.0 and PyTorch 2.8.0; CUDA has not been tested.
Only energy is exposed, not forces or optimization.

InstaDeep [MLIP](https://github.com/instadeepai/mlip) runs a user-supplied
ViSNet archive, not a PyTorch ViSNet model or the other MLIP architectures.
Install `mlip==0.2.6` in a separate Python 3.11-3.13 environment. The tested
CPU dependency combination is `jax==0.8.3` and `flax==0.12.2`; newer
dependency combinations may be incompatible. Supply a trusted local archive
using `--mlip-model-path`; no weights are downloaded. The caller must select a
ViSNet archive with energies in eV, lengths in Angstrom, and suitable training
data, elements, and energy reference for the system. MLIP checks model element
compatibility, but the workflow cannot verify the archive's architecture,
units, or scientific suitability. Check the model's license and your rights:
the [InstaDeep pretrained models](https://huggingface.co/InstaDeepAI/mlip_models_organics_v2)
have non-commercial restrictions distinct from the library's code license.

Use `--method ViSNet --basis none --charge 0 --multiplicity 1`. Only neutral
singlet, nonperiodic, unconstrained structures with an even electron count
are accepted; charge and multiplicity are passed to MLIP, but whether they
affect predictions depends on the model. Other input metadata, initial charges,
magnetic moments, tags, and velocities are ignored. CPU is enforced;
`--nprocs` sets BLAS/OpenMP thread variables but does not guarantee a limit
on JAX threads. Only energy is exposed. A randomly initialized model was used
to test the interface; pretrained model predictions have not been validated.

AIMNet2 is a molecular machine-learned potential, not an electronic-structure
calculation. Install `aimnet[ase]>=0.2.6,<0.3` in a separate Python 3.11+
environment and supply a local official AIMNet2 wB97M-D3 ensemble member 0–3
with `--aimnet2-model-path`. Obtain the files from the
[official model guide](https://isayevlab.github.io/aimnetcentral/models/guide/);
this workflow does not download them and verifies their official SHA-256
before loading. Other model families and custom models are not supported.
Check the model license and provenance; model loading may execute code.

Use `--method AIMNet2 --basis none` and the molecule's integer `--charge`.
Only singlets (`--multiplicity 1`) are supported; the standard model ignores
spin. Input must be nonperiodic and unconstrained and contain only H, B, C,
N, O, F, Si, P, S, Cl, As, Se, Br, or I. The workflow rejects H-H distances
below 0.8 Angstrom, following the [model's known limitation](https://isayevlab.github.io/aimnetcentral/models/aimnet2/).
The model was trained on isolated molecules, not bulk materials or surfaces,
and may be unreliable outside its training domain or for multireference
systems. Validate predictions independently. Input metadata and atomic
properties other than positions and elements are ignored. CPU is the default;
`--aimnet2-device cuda` selects CUDA and `--nprocs` sets thread counts.
Only a single member's energy is returned, not an ensemble average,
uncertainty, forces, or optimization. CPU inference was tested with member 0,
AIMNet 0.2.6, and PyTorch 2.11.0; CUDA and other members were not tested.

DeePMD-kit uses a machine-learned potential, not an electronic-structure
calculation. Install DeePMD-kit 3.2.1 through 3.2.x, ASE, and the backend
required by your model in the interpreter passed as `--executable`. Supply a
**trusted** local model file with `--deepmd-model-path`; model loading may
execute code. This workflow does not download the model. For multitask
models, select the desired head when freezing the model. Check its provenance, license,
supported elements, training domain, units, and backend requirements.
Frozen single-file `.pb`, `.pth`, `.pt2`, and `.pte` models are accepted.
Unfrozen `.pt` checkpoints and Paddle `.json` models, which require an
additional parameters file, are not supported.
The workflow expects the model's energy and length units to be eV and
Angstrom. Its model type map must uniquely identify the input elements by
chemical symbol; custom mappings are not supported.

Use `--method DeePMD --basis none --charge 0 --multiplicity 1`. These are
placeholders, not electronic-state controls. Models requiring frame or atomic
parameters, magnetic moments, charge-spin embeddings, or electric fields are
not supported. Only fully periodic or nonperiodic geometries are accepted:
the DeePMD ASE adapter treats any periodic axis as fully periodic. Periodic
inputs require a finite, full-rank cell. Constraints are rejected; initial
charges, magnetic moments, tags, velocities, and input metadata are ignored.
The backend and device are selected by DeePMD-kit and its environment, not
by this workflow. `--nprocs` sets DeePMD intra-op and BLAS/OpenMP thread
counts; inter-op threads are set to one. See the [DeePMD ASE guide](https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/ase.html)
and [runtime environment variables](https://docs.deepmodeling.com/projects/deepmd/en/latest/env.html).
Model accuracy depends on its training data; validate against appropriate
references. Only energy is exposed, not forces, stress, or optimization.
CPU integration was tested with an official PyTorch `.pth` test model,
DeePMD-kit 3.2.1, and PyTorch 2.11.0. Other formats and GPU inference were
not tested.

NequIP uses a machine-learned potential, not an electronic-structure
calculation. Install NequIP 0.19.3 through 0.19.x and ASE in the Python
environment passed as `--executable`. Supply a **trusted** local compiled
NequIP-framework model with `--nequip-model-path`; loading model files can
execute code. This workflow does not download or validate the model. Check
its provenance, license, supported elements, training domain, and units.
The model must be compatible with the selected environment and device. For
example, compile a checkpoint or package for CPU and ASE with:

```bash
OMP_NUM_THREADS=1 nequip-compile /path/to/model.ckpt /path/to/model.nequip.pt2 \
  --device cpu --mode aotinductor --target ase
```

`--nequip-device cuda` selects CUDA; the compile-time and inference devices
must match. AOTInductor models are sensitive to PyTorch and system
compatibility, and CPU compiled kernels may use the thread count set at
compilation. `--nprocs` sets runtime PyTorch and BLAS/OpenMP thread counts.
See the [NequIP ASE guide](https://nequip.readthedocs.io/en/latest/integrations/ase.html)
and [PyTorch compatibility notes](https://nequip.readthedocs.io/en/latest/guide/reference/pytorch_compatibility.html).
TorchScript `.nequip.pth` models supported by the installed NequIP/PyTorch
combination may also be used. Legacy NequIP releases are not supported.
CPU integration was tested with an untrained NequIP model compiled with
TorchScript, NequIP 0.19.3, and PyTorch 2.9.1; AOTInductor and CUDA were
not tested.

The two conversion factors are **required**: `--nequip-energy-units-to-ev`
is eV per model energy unit, and `--nequip-length-units-to-angstrom` is
Angstrom per model length unit. Use `1` for each only if the model was trained
in eV and Angstrom. This workflow converts input coordinates and cell to model
length units before inference and reports energy in eV. By default, model type
names are assumed to be the same as chemical symbols. If they differ, specify
`--nequip-species-map ELEMENT TYPE` once for every input element, for example
`--nequip-species-map Si silicon`. Verify the mapping against the model; it
cannot be inferred safely.

Use `--method NequIP --basis none --charge 0 --multiplicity 1`. The basis,
charge, and multiplicity are placeholders, not electronic-state controls.
Periodic, partially periodic, and nonperiodic inputs are accepted; periodic
inputs require a finite, full-rank cell. Constraints are rejected; initial
charges, magnetic moments, tags, velocities, and input metadata are ignored.
Accuracy depends on the checkpoint and cannot be inferred from its name.
Validate predictions against appropriate references. Only energy is exposed,
not forces, stress, or optimization.

ORB is a machine-learned potential, not an electronic-structure calculation.
Install `orb-models==0.7.0` and ASE in a separate Python 3.12 or later
environment. Obtain the
[ORB v3 conservative inf OMat checkpoint](https://orbitalmaterials-public-models.s3.us-west-1.amazonaws.com/forcefields/orb-v3/orb-v3-conservative-inf-omat-20250404.ckpt)
separately, verify its terms and provenance, and supply its path via
`--orb-model-path`. The workflow never downloads a model. Only trusted
compatible weights should be used; the checkpoint checksum and package version
are recorded, but the workflow cannot verify whether weights are official or
fine-tuned. CPU testing used ORB 0.7.0, PyTorch 2.8.0, and the linked
checkpoint; CUDA has not been tested.

Use `--method orb-v3-conservative-inf-omat --basis none --charge 0
--multiplicity 1`. Charge, multiplicity, and basis are placeholders. This
integration accepts only unconstrained, fully periodic structures with a
finite full-rank cell and atomic numbers 1-117. Initial charges, magnetic
moments, tags, velocities, and metadata are ignored. CPU is the default;
`--orb-device cuda` selects CUDA and `--nprocs` sets PyTorch and BLAS/OpenMP
threads. Inference uses `float32-highest` precision without compilation. The
model's 6 Angstrom cutoff and maximum 120 neighbors per atom can limit accuracy;
despite its name, `inf` is not mathematically unlimited. The model was trained
on bulk materials and may be inaccurate outside its training domain. Validate
results independently. Only energy is exposed, not forces, stress, or
optimization.

[SCM ADF](https://www.scm.com/doc/ADF/index.html) requires a licensed AMS
installation, an initialized AMS environment, and an interpreter containing
PLAMS and ASE. This integration is tested with a simulated PLAMS client only;
it has not been run with a licensed ADF installation. It accepts nonperiodic,
unconstrained, closed-shell singlets with a positive even electron count.
Use `--method PBE --basis TZP`; TZP is an ADF Slater-type orbital basis,
not a Gaussian basis. The calculation specifies an all-electron basis,
scalar ZORA relativity, and equal primary and secondary SCF thresholds of
1e-6. `--nprocs` sets the number of AMS processes. Basis availability depends
on the installation and elements.

**ADF energy is referenced to neutral spherical atomic fragments, not to bare
nuclei and electrons.** The reported eV value is the normal AMS/ADF energy,
not an absolute electronic total energy; do not directly compare it with
absolute energies from other engines. See SCM's
[bond energy documentation](https://www.scm.com/doc/ADF/Input/Bond_energy_analysis.html).
Metadata records `adf_energy_reference`. The workflow rejects jobs reporting
any AMS or ADF warning, including warnings unrelated to convergence; normal
termination alone does not independently prove SCF convergence. Inspect the
ADF output and validate the result.

[Matlantis PFP](https://matlantis.com/en/product/about-pfp/) is a commercial
machine-learned potential, not an electronic-structure calculation. A
subscription and a suitably configured Matlantis environment containing
`pfp_api_client` and ASE are required; follow the provider's instructions for
access and authentication. This integration follows the provider's documented
ASE calculator API, but has only been tested with a simulated client, not a
live Matlantis account.

The client sends the structure to Matlantis services. Use
`--matlantis-allow-remote` only when sharing the geometry is permitted and
you accept any associated charges. The workflow does not accept or store
credentials as options. Use `--method PFP --basis none --charge 0
--multiplicity 1` and an explicit `--matlantis-model-version` such as
`v8.0.0`. Charge and multiplicity are placeholders. The calculation mode is
explicitly PBE; the requested model version is recorded but not independently
verified. The provider determines model availability, supported elements,
limits, and access. Only nonperiodic or fully periodic unconstrained
geometries are supported; periodic cells must be finite and full-rank.
Initial charges, magnetic moments, tags, velocities, and metadata are ignored.
`--nprocs 1` is a placeholder and does not control remote resources. Only
energy is exposed. Verify results independently.

MatterSim is a machine-learned potential, not an electronic-structure
calculation. Install `mattersim==1.2.5` and ASE in a Python 3.12 or 3.13
environment and pass its interpreter as `--executable`. Obtain a compatible
M3GNet checkpoint separately from [MatterSim](https://github.com/microsoft/mattersim)
and supply its local path with `--mattersim-model-path`. The workflow does not
download the model. Check its provenance and terms, and use only a trusted
checkpoint: loading it can execute code. The upstream model card identifies the
official v1 checkpoints as MIT-licensed. The model checksum and package version
are recorded; the workflow does not infer a model variant from the file name.
CPU testing used the official v1.0.0-1M checkpoint, PyTorch 2.6.0, and
PyTorch Geometric 2.8.1. CUDA has not been tested.

Use `--method MatterSim --basis none --charge 0 --multiplicity 1`; basis,
charge, and multiplicity are placeholders rather than electronic-state controls.
Only fully periodic, unconstrained structures with a finite, full-rank cell
are supported. Initial charges, magnetic moments, tags, velocities, and metadata
are ignored. CPU is the default; `--mattersim-device cuda` selects CUDA and
`--nprocs` sets PyTorch and BLAS/OpenMP thread counts. Element support depends
on the checkpoint. MatterSim v1 is intended for materials; upstream cautions
that surfaces, interfaces, long-range interactions, and organic polymers may
be inaccurate. Validate results against appropriate references. Only energy is
exposed, not forces, stress, or optimization.

MatGL/M3GNet is a machine-learned potential, not an electronic-structure
calculation. Install MatGL 4.1 or later and ASE in the Python environment
passed as `--executable`. Supply a compatible, local M3GNet **potential**
directory containing `model.json`, `model.pt`, and `state.pt` with
`--matgl-model-dir`; property-prediction models are not supported. Obtain the
files separately, for example from the
[M3GNet-PES-MatPES-PBE-2025.2 model](https://huggingface.co/materialyze/M3GNet-PES-MatPES-PBE-2025.2).
The workflow does not download them. Verify the model's terms and use only
trusted files. MatGL 3 changed its backend and message passing; old DGL and
other legacy weights are not interchangeable with current weights. This
workflow cannot establish whether a checkpoint was trained with the correct
implementation; check the model's requirements and provenance. CPU testing
used the linked model, MatGL 4.2.0, PyTorch 2.9.1, and PyG 2.8.1. CUDA has
not been tested.

Use `--method M3GNet --basis none --charge 0 --multiplicity 1`; basis,
charge, and multiplicity are placeholders, not electronic-state controls.
Periodic, partially periodic, and nonperiodic geometries are accepted;
periodic inputs require a finite, full-rank cell. Constraints are rejected.
Initial charges, magnetic moments, tags, velocities, and input metadata are
ignored. CPU is the default; `--matgl-device cuda` selects CUDA and `--nprocs`
sets PyTorch and BLAS/OpenMP thread counts. Element support and prediction
accuracy depend on the checkpoint. The linked potential was trained for
materials, so molecular and out-of-domain predictions require particular
care. Validate against appropriate references. Only energy is exposed, not
forces, stress, or optimization.

FAIR-Chem UMA is a machine-learned potential, not an electronic-structure
calculation. Install `fairchem-core` and ASE in the Python environment passed
as `--executable`; this integration uses the `single_point` inference mode
available in `fairchem-core` 2.27.0. Obtain a compatible
[UMA checkpoint](https://huggingface.co/facebook/UMA) separately and supply
its local path with `--uma-model-path`. Access to official weights requires
accepting their terms and may require Hugging Face authentication. Verify
the checkpoint license and use only a **trusted** checkpoint: loading model
files can execute code. The workflow does not download the checkpoint or
verify that it is an UMA model.

Use `--method UMA --basis none` and select the appropriate `--uma-task`:
`omol` for molecules, `omat` for inorganic materials, `oc20`, `oc22`, or
`oc25` for catalysis, `odac` for MOFs, or `omc` for molecular crystals.
Supported tasks depend on the checkpoint. Different tasks represent different
levels of theory; their energies are not directly comparable. For `omol`,
`--charge` and `--multiplicity` are the actual total molecular charge and spin
multiplicity. For the other tasks, use `--charge 0 --multiplicity 1` as
placeholders; magnetic states cannot be selected through these fields.

Nonperiodic, partially periodic, and fully periodic inputs are accepted;
periodic inputs require a finite, full-rank cell. Constraints are rejected.
Initial atomic charges, magnetic moments, tags, velocities, and input metadata
are ignored. CPU is the default; `--uma-device cuda` selects CUDA and
`--nprocs` sets PyTorch and BLAS/OpenMP thread counts. Inference uses float32.
The `omol` training data are nonperiodic; periodic predictions require
particular care. Predictions can be unreliable outside the model's training
domain. Only energy is exposed, not forces, stress, or optimization.

FAIR-Chem eSEN uses the same worker as UMA. Supply a trusted local molecular
eSEN checkpoint, such as `esen_sm_conserving_all.pt` from
[OMol25](https://huggingface.co/facebook/OMol25), with `--uma-model-path`;
the official weights are gated and have their own license. Use `--engine uma
--method eSEN --basis none --uma-task omol --charge 0 --multiplicity 1`.
This initial integration accepts only neutral singlet, nonperiodic,
unconstrained geometries with an even electron count. It passes charge and
spin to FAIR-Chem but does not establish whether the model uses them.
The loader does not verify checkpoint architecture, training domain, or
energy reference; select the appropriate model and independently validate
predictions. The eSEN checkpoint has not been tested here; an optional real
comparison can be enabled using the `ASE_WORKFLOWS_ESEN_*` variables above.
All UMA worker, device, and metadata conventions apply.

Microsoft's [LightAIMD](https://github.com/microsoft/LightAIMD) is archived
research software. Build it separately and supply its executable and a
trusted [Basis Set Exchange](https://www.basissetexchange.org/) STO-3G
JSON file containing all input elements. This workflow does not download the
basis. It checks the JSON name and shell layout, but cannot verify that its
numerical parameters are the official STO-3G values.

The initial interface supports restricted HF only: `--method HF --basis
STO-3G`, singlets with a positive even electron count, elements H through
Ne, and nonperiodic unconstrained geometries. Charge is passed to LightAIMD.
It uses a one-vector DIIS subspace to avoid instability observed with the
default on H2; this may slow convergence and does not guarantee a ground
state. It rejects nonconverged calculations and returns the last HF iteration
in eV. `--nprocs 1` is required as a
placeholder: LightAIMD creates its own
thread pool based on available system CPUs, and this option does **not**
limit those threads. BLAS/OpenMP thread variables are set to one. Use care on
shared machines. Inputs and results should be checked independently; only
single-point energies are exposed. A CPU build of the archived source was
compared with PySCF for H2, H2O, and H3+.

[FermiNet](https://github.com/google-deepmind/ferminet) is research software
that trains a neural wavefunction separately for each geometry. Install it
and ASE in the Python environment passed as `--executable`. This initial
interface supports neutral, nonperiodic, unconstrained systems of elements
H through Kr using the default FermiNet architecture and the Adam optimizer,
on CPU.
Explicitly provide training iterations, walker batch size, and HF pretraining
iterations. With zero pretraining iterations specify `--basis none`; otherwise
the basis is used for PySCF HF pretraining, not for the final wavefunction.
The CPU smoke tests used upstream commit `e9d5a604d15c617864e7caefd948d87453b01ae6`,
JAX/JAXlib 0.8.2, and kfac-jax 0.0.8. Newer JAX 0.12.2 failed with the
upstream kfac-jax API; dependency versions may need to be pinned.

The returned energy is the **last training batch's stochastic energy estimate**,
not a convergence-checked result or an independent fixed-wavefunction inference
average. It can be inaccurate even when the run succeeds, and has no calculated
uncertainty. Training can be very expensive; inspect the full training statistics
and independently validate convergence before scientific use. The required
`--nprocs 1` is a placeholder: JAX may create additional threads, so it is not
a CPU resource limit. Use care on shared machines.

OpenMM evaluates a pre-parameterized molecular mechanics System, not a
quantum-chemistry calculation. Install `openmm` and ASE in the Python
environment passed as `--executable`, and supply an OpenMM
[`XmlSerializer`](https://docs.openmm.org/latest/userguide/theory/05_other_features.html#xmlserializer)
**System** XML using `--openmm-system-path`. A force-field definition XML
alone is not a serialized System. For example, a prepared, nonperiodic PDB
whose residues and atoms match an installed force field can be parameterized
separately:

```python
from pathlib import Path
import openmm
from openmm import app

pdb = app.PDBFile("prepared.pdb")
forcefield = app.ForceField("amber14-all.xml")
system = forcefield.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff, constraints=None)
Path("system.xml").write_text(openmm.XmlSerializer.serialize(system))
```

Use the **same atoms in the same order** in the geometry and System. The
workflow checks particle count but cannot verify atom identity, order, bonds,
force-field assignments, or parameters; a mismatched System can produce
incorrect energies. Virtual sites and ASE-constrained geometries are rejected.
System constraints are not applied or checked: the supplied positions are
evaluated as-is. The System's default global parameters and time zero are used.
The geometry must be nonperiodic or fully periodic, matching the System's
periodic forces. For periodic input, its finite, reduced triclinic cell vectors
override the System's default box. Partial periodicity is unsupported.

Use `--method OpenMM --basis none --charge 0 --multiplicity 1`; basis, charge,
and multiplicity are placeholders. Charges and all force parameters come
from the System, not the geometry or those placeholders. Geometry velocities,
initial charges, and magnetic moments are ignored. The default platform is
CPU; `--openmm-platform` can select CPU, Reference, CUDA, or OpenCL if
installed. `--nprocs` sets CPU platform threads; it must be 1 on other
platforms. The returned potential energy is converted from kJ/mol to eV.
No dynamics, minimization, forces, or stress are exposed. Validate the
parameterized System and results independently. The CPU and Reference
platforms were tested with OpenMM 8.2.

AMBER support evaluates a prepared standard AMBER topology using the
AmberTools `sander` Python API, not an electronic-structure calculation.
Install AmberTools with its Python `sander` module, ParmEd, and ASE in the
interpreter passed as `--executable`, and prepare a topology separately
with tools such as `tleap`:

```bash
ase-single-point --geometry prepared.xyz --output amber-energy \
  --engine amber --executable /path/to/amber/bin/python \
  --method AMBER --basis none --charge 0 --multiplicity 1 \
  --amber-topology-path system.prmtop --nprocs 1
```

Only nonperiodic, unconstrained gas-phase geometries and nonperiodic standard
AMBER topologies are supported. Virtual sites, massless particles, CHAMBER and
AMOEBA topologies are rejected. The supplied geometry must have the **same
atoms in the same order** as the topology. Particle count and available
atomic-number entries are checked, but matching elements do not guarantee
matching identities or force-field assignments. The caller must validate the
topology and its parameters. Basis, charge, and multiplicity are placeholders;
charges and parameters come from the topology. A 1000 Angstrom nonbonded
cutoff is used, and the geometry's bounding-box diagonal must be smaller.
No implicit solvent, dynamics, minimization, forces, or stress are exposed.
The energy is converted from kcal/mol to eV. Output includes a topology
snapshot, geometry, worker log, and metadata recording the topology SHA-256
and Python `sander` distribution version (not necessarily the AmberTools
release number). A real water-pair calculation was tested with AmberTools 26.

GROMACS support is **experimental** and evaluates a prepared molecular
mechanics system rather than generating a force field or running dynamics.
Prepare a trusted `.tpr` separately with `gmx grompp`, and provide it alongside
the corresponding ASE geometry, for example:

```bash
ase-single-point --geometry prepared.extxyz --output gromacs-energy \
  --engine gromacs --executable /path/to/gmx \
  --method GROMACS --basis none --charge 0 --multiplicity 1 \
  --gromacs-tpr-path system.tpr --nprocs 1
```

The geometry must have the **same atoms in the same order** as the TPR. The
workflow checks particle count but cannot verify identity, order, bonds,
force-field assignments, or parameters. Charge and multiplicity are
placeholders: the TPR supplies charges and force-field settings. Only fully
periodic `xyz` TPRs and geometries with finite reduced triclinic cells are
supported; the geometry's cell and positions are used in a one-frame rerun.
ASE constraints, virtual sites, position restraints, pulling, free-energy
settings, and active applied-force modules are unsupported. TPR constraints
are not applied to the supplied positions. Other restraints, external inputs,
time-dependent settings, and force-field choices have not been comprehensively
validated: use a suitable self-contained TPR and check results independently.
The workflow writes coordinates in G96 format at nine decimal places in nm;
GROMACS may use mixed precision. Energies are converted from kJ/mol to eV.
`--nprocs` sets OpenMP threads for one rank. Output includes a copy of the TPR,
the geometry, frame, logs, energy data, and metadata with the TPR SHA-256 and
GROMACS version. The real-engine test has been run with GROMACS 2025.4.

TorchANI provides the pretrained [ANI-2x](https://aiqm.github.io/torchani/)
ensemble, a short-range machine-learned potential, not a quantum-chemistry
calculation. Install TorchANI, PyTorch, and ASE in the Python environment
passed as `--executable`; check TorchANI's Python and PyTorch compatibility
requirements separately from this project's. TorchANI downloads and caches
its model parameters on first use, so an uncached run requires network access;
the `TORCHANI_DATA_DIR` environment variable controls its data directory.

The workflow accepts nonperiodic neutral singlets with H, C, N, O, F, S,
and Cl only. Use `--method ANI-2x --basis none`; basis is a required
placeholder. The model averages eight networks; CPU and float64 inference
are used by default, while `--torchani-device cuda` selects CUDA.
`--nprocs` sets PyTorch intra-op and BLAS/OpenMP thread counts. Initial
atomic charges, magnetic moments, velocities, and cell are ignored.
Predictions may be unreliable outside the training domain and lack explicit
long-range electrostatics. Check results against suitable references. Only
energies are exposed here; forces, optimization, periodic input, charged
systems, and open-shell systems are not implemented.

LAMMPS supports a classical, nonperiodic Lennard-Jones `lj/cut` single-point
energy for neutral, single-element atomic clusters. Set the method to `LJ`,
the basis to `none`, the charge to 0, and the multiplicity to 1 (a required
placeholder, not a spin state). Supply the positive well depth `epsilon` in
eV, zero-crossing distance `sigma` in Angstrom, and cutoff in Angstrom.
These are user-selected model parameters; the example values are illustrative,
not universal. The potential is unshifted and truncated at the cutoff, with
no long-range tail correction, electrostatics, or bonded interactions. The
energy is a classical pair potential, not an electronic energy, and is not
directly comparable with the electronic-structure energies above.

The workflow translates the cluster into a fixed-boundary box, uses metal
units and atomic style, and runs zero steps. Initial atomic charges, magnetic
moments, velocities, and masses are ignored. Only `nprocs=1` is supported;
MPI is not launched. Use LAMMPS directly for mixtures, periodic systems,
other force fields, or dynamics.

Psi4 runs in a separate Python process, with `nprocs` specifying its thread
count. It uses a restricted reference for singlets and an unrestricted
reference for higher multiplicities; not every Psi4 method supports both.
Initial atomic magnetic moments are not used to select the spin state.

PySCF runs its Python API in a separate process, with `nprocs` specifying its
thread count. It currently supports HF, PBE, and B3LYP, using restricted
references for singlets and unrestricted references for higher multiplicities.
Initial atomic magnetic moments are not used to select the spin state.

For an optional [DFT-D4](https://dftd4.readthedocs.io/) dispersion
correction, install `dftd4` and ASE in a Python environment and pass that
interpreter with `--dftd4-python`. For example:

```bash
ase-single-point --geometry water.xyz --output water-pbe-d4 \
  --engine pyscf --executable /path/to/pyscf-env/bin/python \
  --method PBE --basis def2-SVP --charge 0 --multiplicity 1 \
  --dftd4-python /path/to/dftd4-env/bin/python
```

The correction is supported for nonperiodic Gaussian, ORCA, NWChem, Psi4,
and PySCF calculations using uncorrected HF, PBE, or B3LYP. It is not a
standalone total-energy method. Other engines and methods are rejected to
avoid applying D4 to incompatible or already dispersion-corrected models.
Ensure the base engine's configuration does not add a dispersion correction
itself; this workflow cannot detect all external engine defaults. D4 uses
the total `--charge`, not input per-atom charges, and its default D4 damping
parameters including the three-body term. The correction is evaluated at
the input geometry, after the base calculation succeeds; no density
relaxation or forces are returned. The interpreter may differ from the
base engine's interpreter. `--nprocs` sets its thread environment. Validate
the choice of method and damping parameters for the intended system.
The PySCF integration was tested with PySCF 2.15.1 and dftd4 4.3.1.

xTB supports GFN0-xTB, GFN1-xTB, and GFN2-xTB; use `--basis none` because
there is no separately selected basis set. `nprocs` controls its parallel
setting and thread environment. Multiplicity minus one is passed as `--uhf`,
the number of unpaired electrons; this does not enable xTB's spin-polarized
mode. Initial atomic charges and magnetic moments are ignored.

`--method GFN-FF` selects xTB's non-electronic force field, not a GFN-xTB
Hamiltonian. It automatically infers topology and uses the specified total
charge. Only nonperiodic, unconstrained geometries with elements H through Rn
are supported here. Set `--multiplicity 1` as a placeholder: GFN-FF does not
model spin, and the usual electron-count/multiplicity parity check is not
applied. Atomic charges and input metadata are ignored. Fragment charges and
topology are inferred by xTB, not supplied by this workflow; inspect them and
validate the result for the chemistry. Parameters and behavior may depend on
the xTB installation and `XTBPATH`; configure and check them independently.
GFN-FF has its own energy scale and includes dispersion; its energies should
not be compared directly to electronic total energies. Only energy is exposed.
CPU integration was tested with xTB 6.7.1.

CP2K uses its command-line executable and currently supports PBE with the GPW
method. Supply a basis from `BASIS_MOLOPT`, a pseudopotential from
`GTH_POTENTIALS`, a vacuum padding in Angstrom on each side, and a plane-wave
cutoff in Ry. Set `CP2K_DATA_DIR` if needed to locate those data files. The same
basis and pseudopotential names are used for every element; select names
available and appropriate for all atoms. The molecule is translated into an
orthorhombic box with nonperiodic boundaries and the MT Poisson solver. Verify
that the box is suitable for the solver and converge the vacuum, cutoff, basis,
and other numerical settings for the intended system; the example values are
not universally sufficient. SCF uses an atomic guess, an `EPS_SCF` of 1e-6,
and at most 100 iterations; other CP2K numerical settings use engine defaults.
Use CP2K directly when you need numerical settings that this workflow does not
expose.
Singlets use restricted Kohn-Sham and higher multiplicities use unrestricted
Kohn-Sham. Initial atomic charges and magnetic moments are ignored. `nprocs`
sets the thread environment for one CP2K process; MPI is not launched.

VASP requires a separately licensed VASP 6 executable and pseudopotentials.
Configure ASE's `VASP_PP_PATH` to contain `potpaw_PBE`. ASE versions that
support `VASP_PP_VERSION` can use it to select an installed versioned
directory; older ASE versions reject it. Specify
`--method PBE`, `--basis plane-wave`, a vacuum padding in Angstrom on each
side, a plane-wave cutoff in eV, and ASE's `minimal` or `recommended`
pseudopotential setup. Potentials must be uncompressed. The selected setup
determines the potential for each element; per-element overrides are not
supported here. Check that the selected potentials are appropriate, and
converge the cutoff and cell size for the system. Example values are not
universally sufficient.

VASP always uses periodic boundary conditions: this workflow puts the molecule
in an orthorhombic supercell and uses only the Gamma point. Periodic-image
interactions remain; charged cells also have a compensating background. No
finite-size, dipole, or charge correction is applied. Singlets use
spin-unpolarized DFT. Higher multiplicities use collinear spin polarization
with `NUPDOWN` set to multiplicity minus one and a uniform initial moment;
this fixes spin projection, not necessarily a pure total-spin state. Initial
atomic charges and magnetic moments are ignored. The workflow uses
`PREC=Accurate`, `EDIFF=1e-6`, at most 100 SCF steps, Gaussian smearing
(`ISMEAR=0`, `SIGMA=0.05` eV), no symmetry, and no ionic relaxation. The
reported energy is ASE's energy without entropy, not VASP's free energy.
Other numerical settings use VASP defaults. Use VASP directly for settings
this workflow does not expose. `nprocs` sets the thread environment for one
process; MPI is not launched.

GPAW runs in a separate Python process and requires installed PAW datasets
for every element. It supports PBE in finite-difference mode: specify `grid`
as the basis, vacuum padding in Angstrom on each side, and approximate grid
spacing in Angstrom. The molecule is centered in a nonperiodic orthorhombic
box. Converge both vacuum and grid spacing for the system; examples are not
universally sufficient. GPAW's energy is relative to the neutral reference
atoms used to generate the PAW datasets, not an absolute molecular energy.
Singlets are spin-paired; higher multiplicities fix the spin projection at
multiplicity minus one, not necessarily a pure total-spin state. Initial atomic
charges and magnetic moments are ignored. Occupations use zero-width
Fermi-Dirac, symmetry is disabled, and other settings use GPAW defaults.
`nprocs` sets the thread environment for one process; MPI is not launched.
Use GPAW directly for other modes or numerical settings.

Quantum ESPRESSO uses `pw.x` with PBE and a plane-wave basis. Supply a
well-formed XML, scalar-relativistic or nonrelativistic UPF 2 file for every element, vacuum
padding in Angstrom, and wavefunction and charge-density cutoffs in Ry. Select
compatible PBE pseudopotentials and converge both cutoffs and the cell size;
the example values are not universally sufficient. The workflow checks UPF
element names and valence-electron consistency, but does not establish
pseudopotential quality or functional compatibility.

The molecule is centered in a periodic orthorhombic supercell with Gamma-point
sampling. Periodic-image interactions remain; charged cells have a
compensating background. No finite-size, dipole, or charge correction is
applied. Singlets are spin-unpolarized; higher multiplicities fix the spin
projection to multiplicity minus one, not necessarily a pure total-spin
state. Initial atomic charges and magnetic moments are ignored. Occupations
are fixed, symmetry is disabled, `conv_thr` is 1e-8 Ry, and at most 100 SCF
iterations are used; other settings use Quantum ESPRESSO defaults. `nprocs`
sets the thread environment for one process; MPI is not launched. Use Quantum
ESPRESSO directly for other settings.

DFTB+ uses the self-consistent-charge DFTB (SCC-DFTB/DFTB2) Hamiltonian for
nonperiodic molecules. Supply a compatible Slater-Koster parameter directory
containing `ELEMENT-ELEMENT.skf` for every ordered pair of elements, and the
maximum angular momentum (`s`, `p`, `d`, or `f`) for each element. Select
these settings using the parameter set's documentation; do not mix
incompatible parameter sets. DFTB+ supports only singlets in this workflow,
including charged singlets. Initial atomic charges and magnetic moments are
ignored. The SCC tolerance is 1e-8 electrons, with at most 200 iterations;
third-order corrections, dispersion, and other optional models are not
enabled. Other settings use DFTB+ defaults. `nprocs` sets the thread
environment for one process; MPI is not launched. Verify that the chosen
parameters and method are suitable for the system; use DFTB+ directly for
additional methods and spin-polarized calculations.

The output directory must not already exist. It contains engine input/output
files, `geometry.xyz` (or `geometry.json` for MACE-MP, CHGNet, OpenMM, UMA, MatGL, NequIP, and DeePMD-kit), and `metadata.json` with the settings, ASE version, and
energy in eV. Psi4 and PySCF also write input settings, calculator output,
worker logs, and results, and record the worker's ASE and engine versions in
metadata. PySCF also writes an SCF checkpoint. xTB writes `xtb.log` and
records its version in metadata. GFN-xTB also writes `xtbout.json`, whose
energy is checked against the log. GFN-FF instead checks the final energy
against the force-field summary and verifies the reported total charge; it
may also write topology and charge files.
CP2K writes `cp2k.inp` and `cp2k.log` and records its version in metadata.
GPAW writes input settings, `gpaw.log`, a worker log, and results; metadata
records the worker's ASE and GPAW versions.
Quantum ESPRESSO writes `espresso.pwi`, `espresso.pwo`, a scratch directory,
and copies the supplied UPF files into `pseudo/`; metadata records its version.
Handle copied pseudopotentials according to their respective licenses.
DFTB+ writes `dftb_in.hsd`, `geometry.gen`, `dftb.log`, `detailed.out`, and
copies the required parameter files into `slakos/`; metadata records its
version. Handle and cite the copied parameters according to their licenses.
Q-Chem writes `qchem.in`, `qchem.out`, and `qchem-launcher.log`; metadata
records its version.
Turbomole writes `define.in`, `define.log`, `dscf.log`, `coord`, `control`,
and `energy`, among its other input and output files.
GAMESS-US writes a uniquely named `gamess_*.inp` and `gamess.log`; metadata
records its version. The launcher may write additional files to its configured
scratch locations.
ABINIT writes `abinit.abi`, `abinit.abo`, `abinit.log`, and copies the
pseudopotentials to `pseudo/`; metadata records its version. Handle copied
pseudopotentials according to their respective licenses.
FHI-aims writes `geometry.in`, `control.in`, and `aims.out`; metadata records
its version. `control.in` includes the supplied species definitions, so
handle it according to their license.
CASTEP writes `calculation.cell`, `calculation.param`, `calculation.castep`,
and `castep.log`; metadata records its version.
MOPAC writes `calculation.mop`, `calculation.out`, and `mopac.log`; metadata
records its version and identifies the energy quantity as `heat_of_formation`.
OpenMolcas writes `calculation.input`, `geometry.xyz`, and `openmolcas.log`,
among other output files; metadata records its version.
Dalton writes `calculation.dal`, `calculation.mol`, `calculation.out`, and
`dalton-launcher.log`; metadata records its version.
CFOUR writes `ZMAT`, a copy of `GENBAS`, and `cfour.log`, among other files;
metadata records its version. Handle the basis library according to its license.
Molpro writes `calculation.inp`, `calculation.out`, and
`molpro-launcher.log`, along with its scratch and wavefunction files;
metadata records the Molpro version.
TeraChem writes `geometry.xyz`, `terachem.in`, `terachem.log`, and scratch
files; metadata records the TeraChem version.
Jaguar writes `geometry.xyz`, `calculation.in`, `calculation.out`,
`jaguar-launcher.log`, and job-control files; metadata records its version.
QuantumATK writes `geometry.xyz`, `quantumatk-input.json`,
`quantumatk-result.json`, and `quantumatk-worker.log`; metadata records its version.
SIESTA writes `siesta.fdf`, `siesta.log`, and copies the PSML files as
`ELEMENT.psml`; metadata records its version. Handle the copies according to
their licenses.
MACE-OFF writes `mace_off-input.json`, `mace_off-result.json`, and
`mace_off-worker.log`; metadata records the MACE version and checkpoint
SHA-256. The checkpoint itself is not copied.
MACE-MP writes `geometry.json` in ASE JSON format, `mace_mp-input.json`,
`mace_mp-result.json`, and `mace_mp-worker.log`; metadata records its MACE
version and checkpoint SHA-256. The checkpoint itself is not copied.
CHGNet writes `geometry.json`, `chgnet-input.json`, `chgnet-result.json`, and
`chgnet-worker.log`. Metadata records the package version, model version, and
a SHA-256 fingerprint of the loaded model state (tensor names, types, shapes,
and data).
OpenMM writes `geometry.json`, `openmm-input.json`, `openmm-result.json`, and
`openmm-worker.log`; metadata records the OpenMM version and a SHA-256
checksum of the System XML bytes used. The System XML is not copied.
UMA writes `geometry.json`, `uma-input.json`, `uma-result.json`, and
`uma-worker.log`; metadata records the FAIR-Chem version and checkpoint
SHA-256. The checkpoint is not copied.
MLIP writes `geometry.xyz`, `mlip-input.json`, `mlip-result.json`, and
`mlip-worker.log`; metadata records the MLIP version and archive SHA-256.
The archive is not copied.
LightAIMD writes `geometry.xyz`, a snapshot `lightaimd-basis.json`, and
`lightaimd.log`; metadata records the executable and basis SHA-256 digests.
The archived executable does not report a version.
FermiNet writes `geometry.xyz`, `ferminet-input.json`, `ferminet-result.json`,
`ferminet-worker.log`, and training data under `ferminet-training/`. Metadata
identifies the energy estimator as `last_training_batch`.
ADF writes `geometry.xyz`, `adf-input.json`, `adf-result.json`, and
`adf-worker.log`, with PLAMS job files under `adf-plams/`. Metadata records
the ADF release and fragment energy reference.
Matlantis writes `geometry.json`, `matlantis-input.json`, `matlantis-result.json`,
and `matlantis-worker.log`; metadata records the requested model version,
calculation mode, and client version. Diagnostic logs may contain provider
details and should be handled accordingly.
MatGL writes `geometry.json`, `matgl-input.json`, `matgl-result.json`, and
`matgl-worker.log`. The result records SHA-256 checksums for all three model
files; metadata records the MatGL version and a combined fingerprint, computed
as SHA-256 of their sorted, compact JSON checksum mapping. The model files
are not copied.
MatterSim writes `geometry.json`, `mattersim-input.json`,
`mattersim-result.json`, and `mattersim-worker.log`; metadata records the
MatterSim version and checkpoint SHA-256. The checkpoint is not copied.
ORB writes `geometry.json`, `orb-input.json`, `orb-result.json`, and
`orb-worker.log`; metadata records the package version and checkpoint SHA-256.
The checkpoint is not copied.
NequIP writes `geometry.json`, `nequip-input.json`, `nequip-result.json`, and
`nequip-worker.log`; metadata records the NequIP version and compiled-model
SHA-256. The model is not copied.
DeePMD-kit writes `geometry.json`, `deepmd-input.json`, `deepmd-result.json`,
and `deepmd-worker.log`. The result records the model type map; metadata
records the DeePMD-kit version and model SHA-256. The model is not copied.
AIMNet2 writes `geometry.xyz`, `aimnet2-input.json`, `aimnet2-result.json`,
and `aimnet2-worker.log`; metadata records its version and model SHA-256.
AceFF writes `geometry.xyz`, `aceff-input.json`, `aceff-result.json`, and
`aceff-worker.log`; metadata records the TensorNet package version and model
SHA-256. The checkpoint is not copied.
When DFT-D4 is enabled, `dftd4-input.json`, `dftd4-result.json`, and
`dftd4-worker.log` contain its settings and result. Metadata records the
separate base and D4 energies, D4 package version, and resolved interpreter.
The top-level energy is their sum.
TorchANI writes `torchani-input.json`, `torchani-result.json`, and
`torchani-worker.log`; metadata records the TorchANI version and a SHA-256
fingerprint of the loaded model state (tensor names, types, shapes, and data).
LAMMPS writes `lammps.in`, `lammps.data`, and `lammps.log`; metadata records
its version.
VASP writes its inputs, `OUTCAR`, `vasprun.xml`, `vasp.out`, and a worker log;
metadata records its version, valence-electron count, and selected
pseudopotential paths. Its output includes a `POTCAR` assembled from your
licensed files; handle and share it according to your VASP license.
The engine may create additional files. Metadata is written last; failure can
leave a partial directory without metadata. Gaussian and ORCA must report
normal termination, as must xTB, CP2K, VASP, Quantum ESPRESSO, DFTB+, Q-Chem, Turbomole, GAMESS-US, ABINIT, FHI-aims, CASTEP, MOPAC, OpenMolcas, Dalton, CFOUR, SIESTA, and LAMMPS; Molpro, TeraChem, and Jaguar must report completed RHF output; NWChem must report its timing
marker, and the Psi4, PySCF, GPAW, MACE-OFF, MACE-MP, CHGNet, OpenMM, UMA, MatGL, NequIP, DeePMD-kit, AIMNet2, and TorchANI Python calls must return successfully. PySCF,
CP2K, VASP, GPAW, Quantum ESPRESSO, DFTB+, Q-Chem, ABINIT, FHI-aims, MOPAC, OpenMolcas, Dalton, CFOUR, Molpro, TeraChem, Jaguar, QuantumATK, and SIESTA must also converge their SCF calculations. All engines must return a
finite energy, but these checks do not establish scientific validity. Check
the original engine output and convergence.

## Python API

```python
from ase_calculator_workflows import SinglePointConfig, read_geometry, run_single_point

config = SinglePointConfig(
    engine="orca", executable="/path/to/orca", method="B3LYP",
    basis="def2-SVP", charge=0, multiplicity=1, nprocs=1,
)
result = run_single_point(read_geometry("water.xyz"), "water-orca", config)
print(result.energy_ev, result.metadata)
```

For GFN-FF, set `engine="xtb"`, `method="GFN-FF"`, `basis="none"`, and
`multiplicity=1`, and supply the xTB executable.

For CP2K, set `engine="cp2k"` and pass `cp2k_vacuum` (Angstrom),
`cp2k_cutoff` (Ry), and `cp2k_potential` to `SinglePointConfig` in addition to
the common settings.

For VASP, set `engine="vasp"` and pass `vasp_vacuum` (Angstrom),
`vasp_cutoff` (eV), and `vasp_setups` (`"minimal"` or `"recommended"`) to
`SinglePointConfig` in addition to the common settings.

For GPAW, set `engine="gpaw"` and pass `gpaw_vacuum` and
`gpaw_grid_spacing` (both in Angstrom) to `SinglePointConfig`.

For Quantum ESPRESSO, set `engine="espresso"` and pass `espresso_vacuum`
(Angstrom), `espresso_ecutwfc` and `espresso_ecutrho` (Ry), and
`espresso_pseudopotentials` (a dictionary mapping element symbols to UPF
file paths) to `SinglePointConfig`.

For DFTB+, set `engine="dftb"` and pass `dftb_slako_dir` and
`dftb_max_angular_momentum` (a dictionary mapping element symbols to shell
labels) to `SinglePointConfig`.

For ABINIT, set `engine="abinit"` and pass `abinit_vacuum` (Angstrom),
`abinit_cutoff` (Hartree), and `abinit_pseudopotentials` (a dictionary
mapping element symbols to PSP8 file paths) to `SinglePointConfig`.

For FHI-aims, set `engine="aims"`, `basis="numeric"`, and pass
`aims_species_dir` to `SinglePointConfig`.

For CASTEP, set `engine="castep"`, `basis="plane-wave"`, and pass
`castep_vacuum` (Angstrom) and `castep_cutoff` (eV) to `SinglePointConfig`.

For MOPAC, set `engine="mopac"`, `basis="none"`, and select `PM7`, `PM6`,
`PM3`, or `AM1` as the method.

For OpenMolcas, set `engine="openmolcas"`, supply the `pymolcas` executable,
and choose one of the supported methods and bases above.

For Dalton, set `engine="dalton"`, supply the `dalton` launcher, and choose one
of the supported methods and bases above.

For CFOUR, set `engine="cfour"`, supply `xcfour`, and pass the path to the
basis library as `cfour_genbas` to `SinglePointConfig`.

For Molpro, set `engine="molpro"`, `method="HF"`, and supply the Molpro
launcher and a supported basis.

For TeraChem, set `engine="terachem"`, `method="HF"`, `basis="STO-3G"`,
and supply the configured TeraChem executable.

For Jaguar, set `engine="jaguar"`, `method="HF"`, `basis="STO-3G"`,
and supply the configured Jaguar launcher.

For QuantumATK, set `engine="quantumatk"`, `method="PBE"`, `basis="DZP"`,
and supply the configured `atkpython` launcher.

For SIESTA, set `engine="siesta"` and supply `siesta_vacuum` (Angstrom),
`siesta_mesh_cutoff` (Ry), and `siesta_pseudopotentials` (a dictionary
mapping element symbols to PSML file paths).

For MACE-OFF23, set `engine="mace_off"`, `method="MACE-OFF23"`,
`basis="none"`, and `mace_model_path` to a trusted local checkpoint.
Optionally set `mace_device` to `"cpu"` or `"cuda"`.

For MACE-MP, set `engine="mace_mp"`, `method="MACE-MP"`, `basis="none"`,
and `mace_model_path` to a trusted local checkpoint. `mace_device` is optional.

For CHGNet, set `engine="chgnet"`, `method="CHGNet"`, and `basis="none"`.
Optionally set `chgnet_device` to `"cpu"` or `"cuda"`.

For OpenMM, set `engine="openmm"`, `method="OpenMM"`, `basis="none"`, and
`openmm_system_path` to a serialized System XML. Optionally select
`openmm_platform`.

For GROMACS, set `engine="gromacs"`, `method="GROMACS"`, `basis="none"`,
and `gromacs_tpr_path` to a prepared TPR; see the experimental limitations above.

For AMBER, set `engine="amber"`, `method="AMBER"`, `basis="none"`, and
`amber_topology_path` to a prepared nonperiodic topology.

For UMA, set `engine="uma"`, `method="UMA"`, `basis="none"`,
`uma_model_path` to a trusted checkpoint, and `uma_task` to the desired task.
Optionally set `uma_device` to `"cpu"` or `"cuda"`.

For molecular eSEN, use the same `engine="uma"` configuration with
`method="eSEN"` and `uma_task="omol"`; supply the eSEN checkpoint as
`uma_model_path`.

For LightAIMD, set `engine="lightaimd"`, `method="HF"`, `basis="STO-3G"`,
and `lightaimd_basis_path` to the local BSE JSON file.

For FermiNet, set `engine="ferminet"`, `method="FermiNet"`, and the
`ferminet_iterations`, `ferminet_batch_size`, and
`ferminet_pretrain_iterations` options explicitly.

For ADF, set `engine="adf"`, `method="PBE"`, `basis="TZP"`, and
`executable` to the configured AMS Python interpreter. Its returned energy is
fragment-referenced, as described above.

For Matlantis, set `engine="matlantis"`, `method="PFP"`, `basis="none"`,
an explicit `matlantis_model_version`, and `matlantis_allow_remote=True`.

For MatGL, set `engine="matgl"`, `method="M3GNet"`, `basis="none"`, and
`matgl_model_dir` to a trusted local potential directory. Optionally set
`matgl_device` to `"cpu"` or `"cuda"`.

For MatterSim, set `engine="mattersim"`, `method="MatterSim"`, `basis="none"`,
and `mattersim_model_path` to a trusted local checkpoint. Optionally set
`mattersim_device` to `"cpu"` or `"cuda"`.

For ORB, set `engine="orb"`, `method="orb-v3-conservative-inf-omat"`,
`basis="none"`, and `orb_model_path` to a trusted local checkpoint. Optionally
set `orb_device` to `"cpu"` or `"cuda"`.

For NequIP, set `engine="nequip"`, `method="NequIP"`, `basis="none"`,
`nequip_model_path` to a trusted compiled model, and the required
`nequip_energy_units_to_ev` and `nequip_length_units_to_angstrom` factors.
Optionally set `nequip_device` and `nequip_species_map` (a mapping of each
input element to its model type).

For DeePMD-kit, set `engine="deepmd"`, `method="DeePMD"`, `basis="none"`,
and `deepmd_model_path` to a trusted local frozen model.

For AIMNet2, set `engine="aimnet2"`, `method="AIMNet2"`, `basis="none"`,
and `aimnet2_model_path` to an official model file. Optionally set
`aimnet2_device` to `"cpu"` or `"cuda"`.

For AceFF, set `engine="aceff"`, `method="AceFF-2.0"`, `basis="none"`,
and `aceff_model_path` to the official checkpoint. Optionally set
`aceff_device` to `"cpu"` or `"cuda"`.

For MLIP, set `engine="mlip"`, `method="ViSNet"`, `basis="none"`, and
`mlip_model_path` to the local ViSNet archive.

To apply DFT-D4 to a supported base calculation, set `dftd4_python` to the
interpreter containing ASE and dftd4.

For ANI-2x, set `engine="torchani"`, `method="ANI-2x"`, and `basis="none"`.
Optionally set `torchani_device` to `"cpu"` or `"cuda"`.

For LAMMPS, set `engine="lammps"`, `method="LJ"`, and `basis="none"`, and
pass `lammps_epsilon` (eV), `lammps_sigma`, and `lammps_cutoff` (Angstrom)
to `SinglePointConfig`.

Calculations run local executables with the current user's permissions; only
use trusted executables and inputs. A web service would need isolated workers,
resource limits, access controls, and a separate security review.
