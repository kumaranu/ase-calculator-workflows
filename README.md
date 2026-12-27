# ASE Calculator Workflows

A standalone Python API and CLI for isolated-molecule **single-point energies**
using ASE's Gaussian, ORCA, and NWChem interfaces. This is separate from the
docking website and can be integrated later. Other calculators and workflows
are not yet implemented.

**Research use only; not scientifically validated.** These calculations do
not optimize structures or compute binding energies, free energies, or
frequencies. Select an appropriate electronic structure method, basis,
charge, multiplicity, and geometry; verify SCF convergence and the output
independently. Different methods and engines need not produce comparable
energies. ASE reports energies in eV and coordinates in Angstrom.

## Installation

Python 3.10 or later:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

Install and configure Gaussian, ORCA, or NWChem separately, including any required
licenses, environment variables, runtime libraries, and scratch space. No
engine is included. Supply the executable path or an executable name on PATH;
the examples assume the engines are already configured.
The tests exercise ASE adapters with simulated engine output; they do not
validate an installed engine calculation.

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
```

Input must have exactly one geometry, explicit atoms including hydrogens, and
non-periodic finite coordinates. The method and basis must each be a single
engine-specific token; arbitrary engine input blocks are not supported. Charge
is the total integer charge and multiplicity is 2S+1. Basic electron-count
consistency is checked, not the physical state or chemistry.
NWChem currently supports HF, PBE, and B3LYP and requires `--nprocs 1`.
Its output path may contain only ASCII letters, digits, `/`, `.`, `_`, and
`-`. Open-shell calculations use unrestricted HF or spin-polarized DFT.

The output directory must not already exist. It contains engine input/output
files, `geometry.xyz`, and `metadata.json` with the settings, ASE version, and
energy in eV. The engine may create additional files. Metadata is written last;
failure can leave a partial directory without metadata. Normal termination and
a finite parsed energy are required, but do not alone establish scientific
validity or convergence. Check the original engine output.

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

Calculations run local executables with the current user's permissions; only
use trusted executables and inputs. A web service would need isolated workers,
resource limits, access controls, and a separate security review.
