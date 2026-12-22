"""Quality-control utilities for OpenFE / openmmtools / HybridTopologyFactory alchemical workflows."""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np

DEFAULT_WATER_RESNAMES = frozenset({"HOH", "WAT", "TIP3", "TIP3P", "TP3", "SPC", "SPCE"})


def mask_multistate_unwritten_frames(
    positions_nm: np.ndarray,
    box_vectors_nm: np.ndarray,
    max_physical_coord_nm: float = 1e3,
) -> np.ndarray:
    """Return boolean mask of valid written checkpoint frames from an ``openmmtools.MultiStateReporter`` NetCDF.

    In ``MultiStateReporter`` NetCDF files, ``energies`` and ``states`` are written at every iteration,
    whereas ``positions`` and ``box_vectors`` are written only at ``checkpoint_interval`` iterations;
    unpopulated frames hold NetCDF ``_FillValue`` (~9.9692e36), which overflows naive norm calculations.
    """
    pos = np.ma.filled(positions_nm, np.nan).astype(np.float64, copy=False)
    box = np.ma.filled(box_vectors_nm, np.nan).astype(np.float64, copy=False)
    if pos.ndim != 3 or box.ndim != 3:
        raise ValueError(f"Expected 3D arrays for positions (T, N, 3) and box_vectors (T, 3, 3); got {pos.shape}, {box.shape}")

    finite_pos = np.isfinite(pos).all(axis=(1, 2)) & (np.max(np.abs(pos), axis=(1, 2)) < max_physical_coord_nm)
    finite_box = np.isfinite(box).all(axis=(1, 2)) & (np.max(np.abs(box), axis=(1, 2)) < max_physical_coord_nm)
    pos_vol = np.abs(np.linalg.det(np.where(np.isfinite(box) & (np.abs(box) < max_physical_coord_nm), box, np.eye(3)))) > 1e-6
    return finite_pos & finite_box & pos_vol


def triclinic_mic_contacts(
    positions_nm: np.ndarray,
    box_vectors_nm: np.ndarray,
    group_a_indices: np.ndarray | list[int],
    group_b_indices: np.ndarray | list[int],
    cutoff_nm: float = 0.45,
) -> dict[str, Any]:
    """Compute exact 27-cell triclinic minimum-image contacts between two atom groups.

    Avoids the false-zero contact artifact observed when evaluating raw Euclidean distances on
    rhombic-dodecahedron trajectories where non-covalent ligands and proteins are wrapped independently
    into neighboring triclinic unit cells.
    """
    idx_a = np.asarray(group_a_indices, dtype=int)
    idx_b = np.asarray(group_b_indices, dtype=int)

    pos = np.ma.filled(positions_nm, np.nan).astype(np.float64, copy=False)
    box = np.ma.filled(box_vectors_nm, np.nan).astype(np.float64, copy=False)
    single_frame = pos.ndim == 2
    if single_frame:
        pos = pos[None, :, :]
        box = box[None, :, :]

    valid_mask = mask_multistate_unwritten_frames(pos, box)
    valid_frames = np.flatnonzero(valid_mask)
    shifts_frac = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)), dtype=np.float64)  # (27, 3)

    frame_contacts: list[int] = []
    frame_min_dist_nm: list[float] = []

    for t in valid_frames:
        h_mat = box[t]  # rows are box vectors a, b, c in nm
        h_inv = np.linalg.inv(h_mat)
        ra = pos[t, idx_a]  # (Na, 3)
        rb = pos[t, idx_b]  # (Nb, 3)

        # Reduce pairwise displacements into [-0.5, 0.5) fractional triclinic space, then check all 27 neighbor cells
        # (mandatory for skewed triclinic / rhombic dodecahedron cells where nearest Cartesian image can differ by +-1).
        diff_cart = ra[:, None, :] - rb[None, :, :]  # (Na, Nb, 3)
        diff_frac = diff_cart @ h_inv
        diff_frac -= np.round(diff_frac)

        base_cart = diff_frac @ h_mat  # (Na, Nb, 3)
        shift_cart = shifts_frac @ h_mat  # (27, 3)
        # Compute minimum distance over 27 cells cleanly without allocating (Na, Nb, 27, 3) simultaneously for large Nb
        min_d2 = np.full((len(idx_a), len(idx_b)), np.inf, dtype=np.float64)
        for s_vec in shift_cart:
            d2 = np.sum((base_cart + s_vec[None, None, :]) ** 2, axis=-1)
            np.minimum(min_d2, d2, out=min_d2)

        min_d = np.sqrt(min_d2)
        # Count distinct group_b (e.g., receptor) atoms within cutoff_nm of any group_a (e.g., ligand) atom
        n_contacts = int(np.any(min_d < cutoff_nm, axis=0).sum())
        frame_contacts.append(n_contacts)
        frame_min_dist_nm.append(float(np.min(min_d)))

    return {
        "n_total_frames": int(pos.shape[0]),
        "n_valid_frames": int(len(valid_frames)),
        "valid_frame_indices": [int(i) for i in valid_frames],
        "contacts_per_valid_frame": frame_contacts,
        "min_dist_nm_per_valid_frame": [round(d, 6) for d in frame_min_dist_nm],
    }


def check_protein_component_water_stripping(
    hybrid_topology: Any,
    protein_atom_indices: set[int] | list[int],
    output_selection: str = "not water",
    water_resnames: frozenset[str] = DEFAULT_WATER_RESNAMES,
    warn: bool = True,
) -> dict[str, Any]:
    """Detect structural crystallographic waters inside ``ProteinComponent`` stripped by ``output_indices``.

    In ``OpenFE`` ``RelativeHybridTopologyProtocol``, the default ``output_indices="not water"`` evaluates
    MDTraj's global ``water`` keyword across the entire hybrid topology, stripping retained pocket/catalytic
    waters belonging to ``ProteinComponent`` from ``hybrid_system.pdb`` and ``simulation.nc``.
    """
    prot_set = set(int(i) for i in protein_atom_indices)
    selected_set = set(int(i) for i in hybrid_topology.select(output_selection))

    prot_water_atoms: list[int] = []
    for atom in hybrid_topology.atoms:
        if atom.index in prot_set and atom.residue.name.strip().upper() in water_resnames:
            prot_water_atoms.append(int(atom.index))

    stripped = sorted(i for i in prot_water_atoms if i not in selected_set)
    if stripped and warn:
        warnings.warn(
            f"output_selection={output_selection!r} excludes {len(stripped)} structural water atoms "
            f"that belong to ProteinComponent (indices {stripped[:10]}...). "
            f"Use an explicit chain/resid selection (e.g. 'not water or (chainid 0 and resname HOH)') "
            f"to retain crystallographic pocket waters in output trajectories.",
            UserWarning,
            stacklevel=2,
        )
    return {
        "n_protein_water_atoms": len(prot_water_atoms),
        "n_stripped_protein_water_atoms": len(stripped),
        "stripped_atom_indices": stripped,
    }


def check_hybrid_junction_bond_distortion(
    hybrid_system: Any,
    hybrid_positions_nm: np.ndarray,
    max_distortion_nm: float = 0.025,
) -> dict[str, Any]:
    """Audit ``HarmonicBondForce`` and ``CustomBondForce`` equilibrium lengths vs initial hybrid coordinates.

    Catches cross-model coordinate grafting bugs in ``HybridTopologyFactory`` where copying ``_new_positions``
    for mapped core atoms while retaining ``_old_positions`` for unique old atoms stretches covalent bonds
    (e.g., ``CB-OG`` stretched from 0.141 nm to 0.321 nm when WT and mutant backbones differ by 0.15 nm).
    """
    import openmm
    import openmm.unit as unit

    pos = np.asarray(hybrid_positions_nm, dtype=np.float64)
    violations: list[dict[str, Any]] = []
    max_obs_err = 0.0
    n_checked = 0

    for force in hybrid_system.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            for idx in range(force.getNumBonds()):
                p1, p2, r0, k = force.getBondParameters(idx)
                k_val = k.value_in_unit(unit.kilojoules_per_mole / (unit.nanometer**2))
                if k_val <= 0.0:
                    continue
                r0_nm = float(r0.value_in_unit(unit.nanometer))
                dist_nm = float(np.linalg.norm(pos[int(p1)] - pos[int(p2)]))
                err_nm = abs(dist_nm - r0_nm)
                n_checked += 1
                max_obs_err = max(max_obs_err, err_nm)
                if err_nm > max_distortion_nm:
                    violations.append(
                        {
                            "force": "HarmonicBondForce",
                            "p1": int(p1),
                            "p2": int(p2),
                            "r0_nm": round(r0_nm, 5),
                            "dist_nm": round(dist_nm, 5),
                            "abs_err_nm": round(err_nm, 5),
                        }
                    )
        elif isinstance(force, openmm.CustomBondForce):
            # Perses / OpenFE HybridTopologyFactory interpolates (r0_old, k_old, r0_new, k_new)
            for idx in range(force.getNumBonds()):
                p1, p2, params = force.getBondParameters(idx)
                if len(params) >= 3:
                    r0_candidates = [float(params[0])]
                    if len(params) >= 4 and float(params[3]) > 0.0:
                        r0_candidates.append(float(params[2]))
                    dist_nm = float(np.linalg.norm(pos[int(p1)] - pos[int(p2)]))
                    err_nm = max(abs(dist_nm - r0_c) for r0_c in r0_candidates if r0_c > 0.0)
                    n_checked += 1
                    max_obs_err = max(max_obs_err, err_nm)
                    if err_nm > max_distortion_nm:
                        violations.append(
                            {
                                "force": "CustomBondForce",
                                "p1": int(p1),
                                "p2": int(p2),
                                "r0_candidates_nm": [round(x, 5) for x in r0_candidates],
                                "dist_nm": round(dist_nm, 5),
                                "abs_err_nm": round(err_nm, 5),
                            }
                        )

    return {
        "n_bonds_checked": n_checked,
        "max_abs_distortion_nm": round(max_obs_err, 6),
        "n_violations": len(violations),
        "violations": violations,
        "passed": len(violations) == 0,
    }


def embed_congeneric_preserving_mapped_coords(
    target_mol: Any,
    ref_mol_3d: Any,
    target_to_ref_atom_map: dict[int, int],
    pocket_heavy_xyz_angstrom: np.ndarray | None = None,
    random_seed: int = 2026,
) -> Any:
    """Embed ``target_mol`` while pinning 100% of mapped heavy AND hydrogen atoms to ``0.000000 A`` deviation.

    Eliminates ``HybridTopologyFactory`` ``atom mapping deviates by more than 1.0 A`` warnings caused when
    RDKit ``ETKDGv3`` rotates mapped methyl hydrogens by 120 degrees under heavy-atom-only ``coordMap``,
    and relaxes only unmapped R-group atoms (with optional steric clash avoidance against ``pocket_heavy_xyz_angstrom``).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms
    from rdkit.Geometry import Point3D

    mol = Chem.Mol(target_mol)
    ref_conf = ref_mol_3d.GetConformer(0)

    coord_map: dict[int, Point3D] = {}
    for idx_b, idx_a in target_to_ref_atom_map.items():
        pt = ref_conf.GetAtomPosition(int(idx_a))
        coord_map[int(idx_b)] = Point3D(float(pt.x), float(pt.y), float(pt.z))

    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    params.useRandomCoords = False
    params.SetCoordMap(coord_map)
    mol.RemoveAllConformers()
    cid = AllChem.EmbedMolecule(mol, params)
    if cid < 0:
        params.useRandomCoords = True
        params.SetCoordMap(coord_map)
        cid = AllChem.EmbedMolecule(mol, params)
    if cid < 0:
        raise RuntimeError("RDKit ETKDGv3 failed to embed congeneric target molecule.")

    # Kabsch-align on mapped atoms so unmapped R-group starts in the reference pocket frame,
    # then overwrite every mapped atom (heavy + H) with exact reference coordinates.
    mapped_pairs = [(int(ib), int(ia)) for ib, ia in sorted(target_to_ref_atom_map.items())]
    Chem.rdMolAlign.AlignMol(mol, ref_mol_3d, atomMap=mapped_pairs)
    conf = mol.GetConformer(0)
    for idx_b, pt in coord_map.items():
        conf.SetAtomPosition(idx_b, pt)

    # Constrained MMFF94s relaxation moving ONLY unmapped atoms.
    mp = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if mp is not None:
        ff = AllChem.MMFFGetMoleculeForceField(mol, mp)
        if ff is not None:
            for idx_b in coord_map:
                ff.AddFixedPoint(int(idx_b))
            ff.Minimize(maxIts=500)
    for idx_b, pt in coord_map.items():
        conf.SetAtomPosition(idx_b, pt)

    # Optional steric de-clashing scan on rotatable bonds bridging mapped -> unmapped heavy atoms.
    if pocket_heavy_xyz_angstrom is not None and len(pocket_heavy_xyz_angstrom) > 0:
        pocket = np.asarray(pocket_heavy_xyz_angstrom, dtype=np.float64)
        unmapped_heavy = [
            i for i in range(mol.GetNumAtoms()) if i not in coord_map and mol.GetAtomWithIdx(i).GetAtomicNum() > 1
        ]
        if unmapped_heavy:
            torsions: list[tuple[int, int, int, int]] = []
            for bond in mol.GetBonds():
                u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                    continue
                if (u in coord_map and v in unmapped_heavy) or (v in coord_map and u in unmapped_heavy):
                    anchor, moving = (u, v) if u in coord_map else (v, u)
                    nbr_a = [a.GetIdx() for a in mol.GetAtomWithIdx(anchor).GetNeighbors() if a.GetIdx() != moving and a.GetAtomicNum() > 1]
                    nbr_m = [a.GetIdx() for a in mol.GetAtomWithIdx(moving).GetNeighbors() if a.GetIdx() != anchor and a.GetAtomicNum() > 1]
                    if nbr_a and nbr_m:
                        torsions.append((nbr_a[0], anchor, moving, nbr_m[0]))

            for i0, i1, i2, i3 in torsions[:2]:
                best_deg = rdMolTransforms.GetDihedralDeg(conf, i0, i1, i2, i3)
                best_min_d = -1.0
                for deg in range(-180, 180, 15):
                    rdMolTransforms.SetDihedralDeg(conf, i0, i1, i2, i3, float(deg))
                    pts = np.array([list(conf.GetAtomPosition(k)) for k in unmapped_heavy], dtype=np.float64)
                    min_d = float(np.min(np.linalg.norm(pts[:, None, :] - pocket[None, :, :], axis=-1)))
                    if min_d > best_min_d:
                        best_min_d = min_d
                        best_deg = float(deg)
                rdMolTransforms.SetDihedralDeg(conf, i0, i1, i2, i3, best_deg)
                for idx_b, pt in coord_map.items():
                    conf.SetAtomPosition(idx_b, pt)

    return mol
