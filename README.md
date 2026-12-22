# openmm-cupotential-interop

Cross-architecture verification benchmarks, ABI/packaging diagnostics, and production guardrails for **OpenMM** (8.4–8.6), **NVIDIA cuPotential** (`nv-openmm-plugin` 0.3.5), **ParmEd** (4.3.x), and **OpenFE** / **openmmtools** alchemical free-energy workflows.

---

## Key Empirical Findings & Upstream Traps Covered

### 1. NVIDIA cuPotential (`nv-openmm-plugin` 0.3.5)

1. **Cross-Architecture Parity & Throughput Across Four GPU Microarchitectures (`sm_75`–`sm_100`)**  
   Evaluated on cubic PME systems combining heterogeneous 1-4 scaling (`ff14SB` `0.8333/0.5` + `GLYCAM_06j-1` `1.0/1.0` + `OpenFF 2.2.1` + `TIP3P`, 4 fs solute-only HMR). Single-point relative potential energy agreement is `<= 3.91e-6`, 3N force-vector cosine similarity is `>= 0.9999997`, and 1-4 exception energy residuals (`|ddE_14|`) are `0.00073 kJ/mol` (`0.00017 kcal/mol`).

   | System (`4 fs` HMR, Cubic PME) | Atoms | GPU Architecture | GPU Model | OpenMM 8.4 CUDA (`ns/day`) | cuPotential 0.3.5 (`ns/day`) | Speedup |
   | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
   | `PDB 2HKA` monomer–sterol | 57,085 | Ampere (`sm_86`) | RTX A4000 (16 GB) | 259.68 | 560.52 | **2.16x** |
   | `PDB 2HKA` monomer–sterol | 57,085 | Ada (`sm_89`) | L40S (48 GB) | 581.40 | 1,048.10 | **1.80x** |
   | `PDB 2HKA` monomer–sterol | 57,085 | Blackwell (`sm_100`) | RTX PRO 6000 (96 GB) | 774.20 | 1,331.60 | **1.72x** |
   | Glycosylated heterodimer–sterol | 169,053 | Turing (`sm_75`) | Tesla T4 (16 GB) | 45.67 | 90.04 | **1.97x** |
   | Glycosylated heterodimer–sterol | 169,053 | Ampere (`sm_86`) | RTX A4000 (16 GB) | 99.18 | 233.98 | **2.36x** |
   | Glycosylated heterodimer–sterol | 169,053 | Ada (`sm_89`) | L40S (48 GB) | 226.40 | 475.80 | **2.10x** |
   | Glycosylated heterodimer–sterol | 169,053 | Blackwell (`sm_100`) | RTX PRO 6000 (96 GB) | 298.50 | 641.80 | **2.15x** |

   Full machine-readable measurements: [`benchmarks/cross_arch_cupotential_0p3p5.tsv`](benchmarks/cross_arch_cupotential_0p3p5.tsv).

2. **Host–Device Synchronization Cliff Under Hybrid `nv.NonbondedForce` + Native `CustomCentroidBondForce` (SMD vs. Umbrella Sampling)**  
   `nv.NonbondedForce` and `nv.LangevinMiddleIntegrator` compose cleanly with native OpenMM `CustomCentroidBondForce` and `CustomExternalForce` (`force_cos = 0.999999999`). However, driving steered MD from Python via frequent `context.setParameter()` (every 100 steps) + `getState(getPositions=True)` (every 500 steps) reduces throughput on `RTX A4000` (`169,053` atoms) from **233.98 `ns/day` to 133.50 `ns/day` (`-42.9%`)**. Increasing the parameter-update stride to `1 ps` (250 steps) and state-readout stride to `2 ps` (500 steps) retains **89.5%** of the static ceiling (`84.58` vs. `94.52 ns/day` on `Tesla T4`). See [`benchmarks/smd_us_host_sync_cliff.tsv`](benchmarks/smd_us_host_sync_cliff.tsv).

3. **Linux Wheel Dynamic Linker (`DT_RUNPATH`) & `GLIBC_2.38` Packaging Barriers**  
   - `libOpenMMNvidiaCUDA.so` and `libcupo.so.0.3` in PyPI wheel `nv-openmm-plugin==0.3.5` omit `$ORIGIN/../../nvidia/{cuda_nvrtc,cuda_runtime,nvjitlink,cufft}/lib` from `DT_RUNPATH`. Clean Linux containers fail at context creation with `nvrtc: error: failed to open libnvrtc-builtins.so.13.0` unless `LD_LIBRARY_PATH` is exported prior to Python startup. Additionally, unpinned `nvidia-cuda-nvrtc 13.4` emits PTX rejected by CUDA 13.2 (`595.xx`) drivers (`nvidia-cuda-nvrtc==13.2.86` resolves this).
   - Binary inspection confirms `libcupo.so.0.3` embeds 23 `PTX sm_75` and 24 `SASS sm_75` modules (verified working on `Tesla T4` under Ubuntu 24.04 `GLIBC 2.39`), yet `libOpenMMNvidiaCUDA.so` links against `GLIBC_2.38`, preventing execution on RHEL 8/9 (`glibc 2.28/2.34`) and Ubuntu 22.04 LTS (`glibc 2.35`).

4. **Pre-Flight Prevention of Unrecoverable Cell-List Traps**  
   Passing a vacuum/low-occupancy periodic box, triclinic box vectors, or alchemical `particleParameterOffsets` into `nv.NonbondedForce` can trigger a fatal device trap (`cupo_cell_list_execute: unspecified launch failure`) that poisons the process CUDA context. `cupo_interop.preflight_validate_cupotential_system()` and `swap_to_cupotential()` intercept all three on the host before context creation.

---

### 2. ParmEd, OpenMM, and OpenFE / openmmtools Interoperability Traps

| Module / Function | Failure Mode | Guardrail in `cupo_interop` |
| :--- | :--- | :--- |
| `parmed.Structure.createSystem(rigidWater=True, hydrogenMass=3.0)` | Unlike `openmm.app.ForceField.createSystem` (which skips rigid water) and `parmed.tools.HMassRepartition` (`dowater=False` default), `Structure.createSystem` repartitions rigid `TIP3P` water masses from `[15.9994, 1.008, 1.008]` to `[12.015, 3.0, 3.0] amu`. | `assert_solute_only_hmr()`, `repartition_solute_hydrogens_only()` |
| `openmm.app.PDBFile` | Duplicate atom names inside a residue with blank `altLoc` (`' '`) and distinct 4-char column alignment (`' C  '` vs `'C   '`) are collapsed to a single atom in `PDBFile.topology` with zero warning. | Regression reproducer in `tests/test_interop_and_reproducers.py` |
| `OpenFE` `RelativeHybridTopologyProtocol` (`output_indices="not water"`) | Global MDTraj `not water` selection strips structural/catalytic crystallographic waters retained inside `ProteinComponent` (e.g., `PDB 3GKI` bridging `HOH5`) from `hybrid_system.pdb` and `simulation.nc`. | `check_protein_component_water_stripping()` |
| `openmmtools.MultiStateReporter` (`simulation.nc`) | Unwritten non-checkpoint frames hold `~9.97e36` NetCDF `_FillValue` in `positions`/`box_vectors`; independent covalent-component wrapping in rhombic dodecahedron cells causes naive Euclidean contact checks to report false `0` pocket contacts. | `mask_multistate_unwritten_frames()`, `triclinic_mic_contacts()` (exact 27-cell fractional MIC) |
| `RDKit ETKDGv3` + `HybridTopologyFactory` | Heavy-atom-only `coordMap` rotates mapped methyl hydrogens by 120 deg, emitting `> 1.0 A` atom-mapping warnings; cross-model WT/mutant coordinate grafting can stretch `core-unique` covalent bonds (e.g., `CB-OG` to `3.21 A`). | `embed_congeneric_preserving_mapped_coords()`, `check_hybrid_junction_bond_distortion()` |

---

## Installation & Running the Reproducer Suite

```bash
pip install -e ".[test]"
pytest -q
```

## Quick Usage

```python
from cupo_interop import (
    assert_solute_only_hmr,
    swap_to_cupotential,
    triclinic_mic_contacts,
    verify_singlepoint_parity,
)

# 1. Verify zero HMR mass leak into rigid solvent water
assert_solute_only_hmr(topology, system, expected_solute_h_amu=3.0)

# 2. Pre-flight validate, clone, and swap to cuPotential forces + integrator
cupo_system, cupo_integrator, report = swap_to_cupotential(
    system, temperature_k=298.15, friction_per_ps=1.0, timestep_fs=4.0, seed=1001
)

# 3. Single-point potential energy & 3N force-cosine parity gate against double-precision OpenMM CUDA
parity = verify_singlepoint_parity(system, cupo_system, positions)
assert parity["passed"], parity
```

## License

MIT License. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
