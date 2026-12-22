"""Solute-only hydrogen mass repartitioning (HMR) validators and helpers."""

from __future__ import annotations

from typing import Any

DEFAULT_WATER_RESNAMES = frozenset({"HOH", "WAT", "TIP3", "TIP3P", "TP3", "SPC", "SPCE", "TIP4P", "TIP5P"})
DEFAULT_ION_RESNAMES = frozenset({"NA", "CL", "K", "MG", "CA", "ZN", "NA+", "CL-", "K+", "SOD", "CLA", "POT"})


class WaterHMRLeakError(AssertionError):
    """Raised when rigid water masses have been corrupted by hydrogen mass repartitioning."""


def assert_solute_only_hmr(
    topology: Any,
    system: Any,
    expected_solute_h_amu: float = 3.0,
    water_resnames: frozenset[str] = DEFAULT_WATER_RESNAMES,
    ion_resnames: frozenset[str] = DEFAULT_ION_RESNAMES,
    tol_amu: float = 0.05,
) -> dict[str, Any]:
    """Verify that solute hydrogens carry ``expected_solute_h_amu`` while solvent waters retain physical O/H masses.

    Catches the ``parmed.Structure.createSystem(rigidWater=True, hydrogenMass=3.0)`` leak where
    3-site rigid waters are repartitioned from ``[15.9994, 1.008, 1.008]`` to ``[12.015, 3.0, 3.0]`` amu.
    """
    import openmm.unit as unit

    wat_o_masses: set[float] = set()
    wat_h_masses: set[float] = set()
    sol_h_masses: set[float] = set()
    sol_heavy_min = float("inf")
    n_wat = 0
    n_sol = 0

    for res in topology.residues():
        rname = res.name.strip().upper()
        if rname in water_resnames:
            n_wat += 1
            for atom in res.atoms():
                m = round(system.getParticleMass(atom.index).value_in_unit(unit.dalton), 4)
                if atom.element is not None and atom.element.symbol == "O":
                    wat_o_masses.add(m)
                elif atom.element is not None and atom.element.symbol == "H":
                    wat_h_masses.add(m)
        elif rname in ion_resnames:
            continue
        else:
            for atom in res.atoms():
                n_sol += 1
                m = round(system.getParticleMass(atom.index).value_in_unit(unit.dalton), 4)
                if atom.element is not None and atom.element.symbol == "H":
                    sol_h_masses.add(m)
                elif m > 0.0:
                    sol_heavy_min = min(sol_heavy_min, m)

    if n_wat > 0:
        if not all(15.95 <= m <= 16.05 for m in wat_o_masses) or not all(0.99 <= m <= 1.03 for m in wat_h_masses):
            raise WaterHMRLeakError(
                f"Detected HMR mass leak into rigid solvent water! "
                f"water_O_amu={sorted(wat_o_masses)}, water_H_amu={sorted(wat_h_masses)} "
                f"(expected ~15.999 amu O and ~1.008 amu H)."
            )

    if sol_h_masses and not all(abs(m - expected_solute_h_amu) <= tol_amu for m in sol_h_masses):
        raise AssertionError(
            f"Solute hydrogen masses {sorted(sol_h_masses)} deviate from expected {expected_solute_h_amu} amu."
        )

    return {
        "n_solute_atoms": n_sol,
        "n_water_residues": n_wat,
        "water_O_masses_amu": sorted(wat_o_masses),
        "water_H_masses_amu": sorted(wat_h_masses),
        "solute_H_masses_amu": sorted(sol_h_masses),
        "solute_min_heavy_mass_amu": None if sol_heavy_min == float("inf") else sol_heavy_min,
    }


def repartition_solute_hydrogens_only(
    system: Any,
    topology: Any,
    hydrogen_mass_amu: float = 3.0,
    water_resnames: frozenset[str] = DEFAULT_WATER_RESNAMES,
) -> int:
    """Apply hydrogen mass repartitioning strictly to non-water solute bonds on an existing ``openmm.System``."""
    import openmm.unit as unit

    if hydrogen_mass_amu <= 0.0:
        raise ValueError("hydrogen_mass_amu must be positive")

    n_repartitioned = 0
    target_mass = float(hydrogen_mass_amu) * unit.dalton
    for a1, a2 in topology.bonds():
        if a1.residue.name.strip().upper() in water_resnames:
            continue
        if a1.element is not None and a1.element.symbol == "H":
            h_atom, heavy_atom = a1, a2
        elif a2.element is not None and a2.element.symbol == "H":
            h_atom, heavy_atom = a2, a1
        else:
            continue
        if heavy_atom.element is None or heavy_atom.element.symbol == "H":
            continue
        old_h = system.getParticleMass(h_atom.index)
        old_heavy = system.getParticleMass(heavy_atom.index)
        transfer = target_mass - old_h
        system.setParticleMass(h_atom.index, target_mass)
        system.setParticleMass(heavy_atom.index, old_heavy - transfer)
        n_repartitioned += 1
    return n_repartitioned
