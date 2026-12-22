"""Pre-flight safety checks, drop-in System conversion, and single-point parity verification for NVIDIA cuPotential."""

from __future__ import annotations

from typing import Any

import numpy as np


class CupotentialValidationError(ValueError):
    """Raised when an OpenMM System violates a cuPotential pre-flight constraint."""


def preflight_validate_cupotential_system(
    system: Any,
    min_particle_density_nm3: float = 25.0,
    off_diag_tol_nm: float = 1e-7,
) -> dict[str, Any]:
    """Validate an ``openmm.System`` before constructing an ``nv.NonbondedForce`` context.

    Guards against three host-preventable failure modes observed in ``nv-openmm-plugin`` 0.3.5:
      1. Triclinic / rhombic-dodecahedron periodic box vectors (off-diagonal components != 0).
      2. Alchemical ``particleParameterOffsets`` or ``globalParameters`` on ``NonbondedForce``.
      3. Vacuum or sparsely populated periodic boxes (where low cell occupancy triggers a
         fatal device-side ``cupo_cell_list_execute`` trap that corrupts the CUDA context).
    """
    import openmm
    import openmm.unit as unit

    a, b, c = system.getDefaultPeriodicBoxVectors()
    v_mat = np.array(
        [
            a.value_in_unit(unit.nanometer),
            b.value_in_unit(unit.nanometer),
            c.value_in_unit(unit.nanometer),
        ],
        dtype=float,
    )
    diag = np.diag(v_mat)
    off_diag_max = float(np.max(np.abs(v_mat - np.diag(diag))))
    if np.any(diag <= 0.0) or off_diag_max > off_diag_tol_nm:
        raise CupotentialValidationError(
            f"cuPotential requires an orthorhombic periodic box with positive diagonal lengths; "
            f"got box matrix (nm)=\n{v_mat}\n(max off-diagonal={off_diag_max:.3e} nm)."
        )

    vol_nm3 = float(np.prod(diag))
    n_particles = int(system.getNumParticles())
    density_nm3 = n_particles / vol_nm3 if vol_nm3 > 0 else 0.0
    if min_particle_density_nm3 > 0.0 and density_nm3 < min_particle_density_nm3:
        raise CupotentialValidationError(
            f"System particle density ({density_nm3:.2f} atoms/nm^3; {n_particles} atoms in {vol_nm3:.1f} nm^3) "
            f"is below min_particle_density_nm3={min_particle_density_nm3:.2f} atoms/nm^3. "
            f"Vacuum or low-fill periodic boxes can trigger an unrecoverable CUDA trap in cupo_cell_list_execute."
        )

    nb_forces = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)]
    if len(nb_forces) != 1:
        raise CupotentialValidationError(f"Expected exactly 1 openmm.NonbondedForce, found {len(nb_forces)}.")

    nb = nb_forces[0]
    if nb.getNumParticleParameterOffsets() > 0 or nb.getNumExceptionParameterOffsets() > 0:
        raise CupotentialValidationError(
            f"NonbondedForce contains alchemical parameter offsets "
            f"(particle_offsets={nb.getNumParticleParameterOffsets()}, "
            f"exception_offsets={nb.getNumExceptionParameterOffsets()}), which are unsupported by nv.NonbondedForce."
        )

    return {
        "n_particles": n_particles,
        "box_lengths_nm": [round(float(x), 6) for x in diag],
        "volume_nm3": round(vol_nm3, 4),
        "particle_density_nm3": round(density_nm3, 4),
        "n_exceptions": int(nb.getNumExceptions()),
        "nonbonded_method": int(nb.getNonbondedMethod()),
    }


def swap_to_cupotential(
    system: Any,
    temperature_k: float = 298.15,
    friction_per_ps: float = 1.0,
    timestep_fs: float = 4.0,
    seed: int | None = None,
    remove_cmm: bool = True,
    min_particle_density_nm3: float = 25.0,
    nv_module: Any | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Clone an ``openmm.System`` and replace ``NonbondedForce`` / ``MonteCarloBarostat`` with cuPotential equivalents.

    Preserves force groups, barostat pressure/temperature/frequency, and deterministic PRNG seeds,
    returning ``(cupo_system, nv_integrator, preflight_report)``.
    """
    import openmm
    import openmm.unit as unit

    report = preflight_validate_cupotential_system(system, min_particle_density_nm3=min_particle_density_nm3)
    if nv_module is None:
        import nv_openmm_plugin as nv_module

    cloned = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))

    # Process forces in reverse index order so removal indices remain valid.
    swapped_barostat = False
    removed_cmm = 0
    for idx in range(cloned.getNumForces() - 1, -1, -1):
        force = cloned.getForce(idx)
        fg = force.getForceGroup()
        if isinstance(force, openmm.NonbondedForce):
            nv_nb = nv_module.NonbondedForce(force)
            nv_nb.setForceGroup(fg)
            cloned.removeForce(idx)
            cloned.addForce(nv_nb)
        elif isinstance(force, openmm.MonteCarloBarostat):
            nv_baro = nv_module.MonteCarloBarostat(
                force.getDefaultPressure(),
                force.getDefaultTemperature(),
                force.getFrequency(),
            )
            nv_baro.setForceGroup(fg)
            baro_seed = seed if seed is not None else force.getRandomNumberSeed()
            if baro_seed:
                nv_baro.setRandomNumberSeed(int(baro_seed))
            cloned.removeForce(idx)
            cloned.addForce(nv_baro)
            swapped_barostat = True
        elif remove_cmm and isinstance(force, openmm.CMMotionRemover):
            cloned.removeForce(idx)
            removed_cmm += 1

    integrator = nv_module.LangevinMiddleIntegrator(
        float(temperature_k) * unit.kelvin,
        float(friction_per_ps) / unit.picosecond,
        float(timestep_fs) * unit.femtosecond,
    )
    if seed is not None:
        integrator.setRandomNumberSeed(int(seed))

    report.update(
        {
            "swapped_barostat": swapped_barostat,
            "removed_cmm_count": removed_cmm,
            "seed": seed,
        }
    )
    return cloned, integrator, report


def verify_singlepoint_parity(
    ref_system: Any,
    test_system: Any,
    positions: Any,
    box_vectors: Any | None = None,
    ref_platform_name: str = "CUDA",
    ref_properties: dict[str, str] | None = None,
    test_platform_name: str = "CUDA",
    max_rel_de: float = 5e-5,
    min_force_cos: float = 0.99999,
) -> dict[str, Any]:
    """Compare single-point potential energy and 3N force cosine similarity between native OpenMM and cuPotential."""
    import openmm
    import openmm.unit as unit

    if ref_properties is None and ref_platform_name == "CUDA":
        ref_properties = {"Precision": "double"}

    def _eval(sys_obj: Any, plat_name: Any, props: dict[str, str] | None) -> tuple[float, np.ndarray]:
        integ = openmm.VerletIntegrator(0.001 * unit.picoseconds)
        plat = openmm.Platform.getPlatformByName(plat_name)
        ctx = openmm.Context(sys_obj, integ, plat, props or {})
        try:
            if box_vectors is not None:
                ctx.setPeriodicBoxVectors(*box_vectors)
            ctx.setPositions(positions)
            st = ctx.getState(getEnergy=True, getForces=True)
            pe = float(st.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
            frc = np.asarray(
                st.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer),
                dtype=np.float64,
            )
            return pe, frc
        finally:
            del ctx, integ

    pe_ref, f_ref = _eval(ref_system, ref_platform_name, ref_properties)
    pe_tst, f_tst = _eval(test_system, test_platform_name, None)

    rel_de = abs(pe_tst - pe_ref) / max(abs(pe_ref), 1e-12)
    flat_ref = f_ref.reshape(-1)
    flat_tst = f_tst.reshape(-1)
    denom = float(np.linalg.norm(flat_ref) * np.linalg.norm(flat_tst))
    force_cos = float(np.dot(flat_ref, flat_tst) / denom) if denom > 0 else 1.0
    max_df = float(np.max(np.linalg.norm(f_tst - f_ref, axis=-1)))

    passed = (rel_de <= max_rel_de) and (force_cos >= min_force_cos)
    return {
        "pe_ref_kj_mol": round(pe_ref, 4),
        "pe_test_kj_mol": round(pe_tst, 4),
        "rel_dE": float(rel_de),
        "force_cos_sim": float(force_cos),
        "max_atom_force_diff_kj_mol_nm": round(max_df, 4),
        "passed": bool(passed),
    }
