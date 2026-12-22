"""Self-contained CPU regression tests and minimal reproducible examples (MREs) for OpenMM ecosystem traps."""

from __future__ import annotations

import io
import math
import warnings

import numpy as np
import pytest

from cupo_interop import (
    CupotentialValidationError,
    WaterHMRLeakError,
    assert_solute_only_hmr,
    check_hybrid_junction_bond_distortion,
    check_protein_component_water_stripping,
    embed_congeneric_preserving_mapped_coords,
    mask_multistate_unwritten_frames,
    preflight_validate_cupotential_system,
    repartition_solute_hydrogens_only,
    swap_to_cupotential,
    triclinic_mic_contacts,
)


def test_parmed_water_hmr_leak_detection_and_solute_only_fix():
    """Reproduces ParmEd Structure.createSystem(rigidWater=True, hydrogenMass=3.0) repartitioning rigid water."""
    openmm = pytest.importorskip("openmm")
    parmed = pytest.importorskip("parmed")
    from openmm import app, unit

    # Build a minimal solvated system: 1 methane solute (CH4) + 1 rigid TIP3P water (WAT)
    top = app.Topology()
    ch = top.addChain("A")
    res_sol = top.addResidue("MOL", ch)
    c0 = top.addAtom("C1", app.element.carbon, res_sol)
    hs = [top.addAtom(f"H{i}", app.element.hydrogen, res_sol) for i in range(1, 5)]
    for h in hs:
        top.addBond(c0, h)

    res_wat = top.addResidue("WAT", ch)
    ow = top.addAtom("O", app.element.oxygen, res_wat)
    hw1 = top.addAtom("H1", app.element.hydrogen, res_wat)
    hw2 = top.addAtom("H2", app.element.hydrogen, res_wat)
    top.addBond(ow, hw1)
    top.addBond(ow, hw2)
    top.setPeriodicBoxVectors(
        (
            openmm.Vec3(2.5, 0, 0) * unit.nanometer,
            openmm.Vec3(0, 2.5, 0) * unit.nanometer,
            openmm.Vec3(0, 0, 2.5) * unit.nanometer,
        )
    )

    coords_ang = np.array(
        [
            [5.0, 5.0, 5.0],
            [6.09, 5.0, 5.0],
            [4.63, 6.03, 5.0],
            [4.63, 4.49, 5.89],
            [4.63, 4.49, 4.11],
            [12.0, 12.0, 12.0],
            [12.9572, 12.0, 12.0],
            [11.76, 12.9266, 12.0],
        ]
    )

    struct = parmed.openmm.load_topology(top)
    struct.coordinates = coords_ang
    struct.box = [25.0, 25.0, 25.0, 90.0, 90.0, 90.0]
    for b in struct.bonds:
        b.type = parmed.BondType(300.0, 1.0)
    struct.bond_types.extend([b.type for b in struct.bonds])

    # ParmEd 4.3.1 leaks HMR into rigid WAT ([12.015, 3.0, 3.0] amu)
    sys_leaky = struct.createSystem(
        nonbondedMethod=app.CutoffPeriodic,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        hydrogenMass=3.0 * unit.dalton,
    )
    with pytest.raises(WaterHMRLeakError):
        assert_solute_only_hmr(top, sys_leaky, expected_solute_h_amu=3.0)

    # Clean path: createSystem without HMR, then repartition solute hydrogens only
    sys_clean = struct.createSystem(
        nonbondedMethod=app.CutoffPeriodic,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        hydrogenMass=None,
    )
    n_rep = repartition_solute_hydrogens_only(sys_clean, top, hydrogen_mass_amu=3.0)
    assert n_rep == 4
    report = assert_solute_only_hmr(top, sys_clean, expected_solute_h_amu=3.0)
    assert report["n_water_residues"] == 1
    assert math.isclose(report["water_O_masses_amu"][0], 15.9994, rel_tol=1e-3)
    assert math.isclose(report["water_H_masses_amu"][0], 1.008, rel_tol=2e-3)


def test_openmm_pdbfile_duplicate_atom_name_silent_drop_mre():
    """Demonstrates OpenMM PDBFile dropping duplicate-named ligand atoms when altLoc is blank."""
    pytest.importorskip("openmm")
    from openmm import app

    # Two carbon atoms in residue LIG: different 4-char columns (' C  ' vs 'C   ') strip to 'C' with blank altLoc
    pdb_text = (
        "HETATM    1  C   LIG A   1       1.000   2.000   3.000  1.00  0.00           C  \n"
        "HETATM    2 C    LIG A   1       2.500   2.000   3.000  1.00  0.00           C  \n"
        "END\n"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pdb = app.PDBFile(io.StringIO(pdb_text))
    # Document upstream behavior: 2 HETATM lines collapse to 1 atom in PDBFile.topology with 0 warnings
    assert pdb.topology.getNumAtoms() == 1
    assert len(caught) == 0


def test_cupotential_preflight_catches_vacuum_triclinic_and_alchemical_offsets():
    """Verifies pre-flight host validation before nv.NonbondedForce context initialization."""
    openmm = pytest.importorskip("openmm")
    from openmm import unit

    # 1. Vacuum / low-density box rejected
    sys_vac = openmm.System()
    sys_vac.setDefaultPeriodicBoxVectors(
        openmm.Vec3(10.0, 0.0, 0.0),
        openmm.Vec3(0.0, 10.0, 0.0),
        openmm.Vec3(0.0, 0.0, 10.0),
    )
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    for _ in range(10):
        sys_vac.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.1)
    sys_vac.addForce(nb)

    with pytest.raises(CupotentialValidationError, match="particle density"):
        preflight_validate_cupotential_system(sys_vac, min_particle_density_nm3=25.0)

    # 2. Triclinic rhombic dodecahedron rejected even at liquid density
    sys_tric = openmm.System()
    sys_tric.setDefaultPeriodicBoxVectors(
        openmm.Vec3(2.0, 0.0, 0.0),
        openmm.Vec3(0.0, 2.0, 0.0),
        openmm.Vec3(1.0, 1.0, 1.41421356),
    )
    nb_tric = openmm.NonbondedForce()
    for _ in range(300):
        sys_tric.addParticle(18.0)
        nb_tric.addParticle(0.0, 0.3, 0.1)
    sys_tric.addForce(nb_tric)

    with pytest.raises(CupotentialValidationError, match="orthorhombic"):
        preflight_validate_cupotential_system(sys_tric)

    # 3. Alchemical parameter offset rejected on dense cubic box
    sys_alch = openmm.System()
    sys_alch.setDefaultPeriodicBoxVectors(
        openmm.Vec3(2.0, 0.0, 0.0),
        openmm.Vec3(0.0, 2.0, 0.0),
        openmm.Vec3(0.0, 0.0, 2.0),
    )
    nb_alch = openmm.NonbondedForce()
    nb_alch.addGlobalParameter("lambda_electrostatics", 1.0)
    for _ in range(300):
        sys_alch.addParticle(18.0)
        nb_alch.addParticle(0.1, 0.3, 0.1)
    nb_alch.addParticleParameterOffset("lambda_electrostatics", 0, -0.1, 0.0, 0.0)
    sys_alch.addForce(nb_alch)

    with pytest.raises(CupotentialValidationError, match="alchemical parameter offsets"):
        preflight_validate_cupotential_system(sys_alch)

    # 4. Valid cubic system swaps cleanly via mock nv_module
    sys_ok = openmm.System()
    sys_ok.setDefaultPeriodicBoxVectors(
        openmm.Vec3(2.0, 0.0, 0.0),
        openmm.Vec3(0.0, 2.0, 0.0),
        openmm.Vec3(0.0, 0.0, 2.0),
    )
    nb_ok = openmm.NonbondedForce()
    nb_ok.setForceGroup(2)
    for _ in range(300):
        sys_ok.addParticle(18.0)
        nb_ok.addParticle(0.0, 0.3, 0.1)
    sys_ok.addForce(nb_ok)
    sys_ok.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 298.15 * unit.kelvin, 25))
    sys_ok.addForce(openmm.CMMotionRemover())

    class _MockNV:
        @staticmethod
        def NonbondedForce(src):
            return openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(src))

        @staticmethod
        def MonteCarloBarostat(p, t, freq):
            return openmm.MonteCarloBarostat(p, t, freq)

        @staticmethod
        def LangevinMiddleIntegrator(t, g, dt):
            return openmm.LangevinMiddleIntegrator(t, g, dt)

    cloned, integ, rep = swap_to_cupotential(sys_ok, seed=42, nv_module=_MockNV)
    assert rep["swapped_barostat"] is True
    assert rep["removed_cmm_count"] == 1
    assert cloned.getNumForces() == 2
    assert integ.getRandomNumberSeed() == 42


def test_triclinic_mic_contacts_and_fillvalue_masking():
    """Recovers true pocket contacts across rhombic-dodecahedron boundaries while masking 1e36 NetCDF fill frames."""
    d = 6.0
    h_mat = np.array(
        [
            [d, 0.0, 0.0],
            [0.0, d, 0.0],
            [0.5 * d, 0.5 * d, 0.5 * math.sqrt(2.0) * d],
        ],
        dtype=np.float64,
    )
    # Place receptor atom at (0.10, 0.10, 0.10) nm and ligand atom 0.32 nm away across the triclinic c-vector image
    r_prot = np.array([0.10, 0.10, 0.10])
    r_lig_true = r_prot - np.array([0.18, 0.18, 0.18])  # true distance = sqrt(3 * 0.18^2) = 0.3118 nm (< 0.45 nm)
    r_lig_wrapped = r_lig_true + h_mat[2]  # wrapped across c-vector (~4.95 nm raw Euclidean distance!)

    assert np.linalg.norm(r_lig_wrapped - r_prot) > 4.5  # naive non-MIC check sees 0 contacts

    fill = 9.969209968386869e36
    pos = np.full((3, 2, 3), fill, dtype=np.float64)
    box = np.full((3, 3, 3), fill, dtype=np.float64)
    pos[0] = np.vstack([r_lig_wrapped, r_prot])
    box[0] = h_mat
    pos[2] = np.vstack([r_lig_wrapped, r_prot])
    box[2] = h_mat

    mask = mask_multistate_unwritten_frames(pos, box)
    assert mask.tolist() == [True, False, True]

    res = triclinic_mic_contacts(pos, box, group_a_indices=[0], group_b_indices=[1], cutoff_nm=0.45)
    assert res["n_valid_frames"] == 2
    assert res["contacts_per_valid_frame"] == [1, 1]
    assert math.isclose(res["min_dist_nm_per_valid_frame"][0], math.sqrt(3 * 0.18**2), rel_tol=1e-6)


def test_hybrid_junction_bond_distortion_and_exact_congeneric_embed():
    """Detects stretched core-unique covalent bonds and verifies 0.000000 A mapped-atom coordinate pinning."""
    openmm = pytest.importorskip("openmm")
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    # 1. Stretched CB-OG bond (0.321 nm vs r0=0.141 nm) caught
    sys_hyb = openmm.System()
    sys_hyb.addParticle(12.0)
    sys_hyb.addParticle(16.0)
    bf = openmm.HarmonicBondForce()
    bf.addBond(0, 1, 0.141, 250000.0)
    sys_hyb.addForce(bf)

    bad_pos = np.array([[0.0, 0.0, 0.0], [0.321, 0.0, 0.0]])
    rep_bad = check_hybrid_junction_bond_distortion(sys_hyb, bad_pos, max_distortion_nm=0.025)
    assert rep_bad["passed"] is False
    assert rep_bad["n_violations"] == 1

    # 2. Exact 0.000000 A mapped heavy + H coordinate preservation (toluene -> ethylbenzene)
    ref = Chem.AddHs(Chem.MolFromSmiles("Cc1ccccc1"))
    AllChem.EmbedMolecule(ref, AllChem.ETKDGv3())
    tgt = Chem.AddHs(Chem.MolFromSmiles("CCc1ccccc1"))

    # Map shared toluene core + 2 benzylic hydrogens
    mcs = Chem.MolFromSmarts("Cc1ccccc1")
    ref_match = ref.GetSubstructMatch(mcs)
    tgt_match = tgt.GetSubstructMatch(mcs)
    atom_map = {int(tb): int(ra) for ra, tb in zip(ref_match, tgt_match)}
    # Include the two preserved benzylic hydrogens on the benzylic carbon (index 0 in SMARTS)
    ref_benzylic_hs = [a.GetIdx() for a in ref.GetAtomWithIdx(ref_match[0]).GetNeighbors() if a.GetAtomicNum() == 1]
    tgt_benzylic_hs = [a.GetIdx() for a in tgt.GetAtomWithIdx(tgt_match[0]).GetNeighbors() if a.GetAtomicNum() == 1]
    for rh, th in zip(ref_benzylic_hs[:2], tgt_benzylic_hs[:2]):
        atom_map[int(th)] = int(rh)

    embedded = embed_congeneric_preserving_mapped_coords(tgt, ref, atom_map)
    c_ref = ref.GetConformer(0)
    c_emb = embedded.GetConformer(0)
    max_dev = max(
        np.linalg.norm(np.array(list(c_emb.GetAtomPosition(ib))) - np.array(list(c_ref.GetAtomPosition(ia))))
        for ib, ia in atom_map.items()
    )
    assert max_dev < 1e-7


def test_protein_component_water_stripping_warning():
    """Detects when OpenFE default output_indices='not water' strips crystallographic waters in ProteinComponent."""
    md = pytest.importorskip("mdtraj")
    top = md.Topology()
    ch_p = top.add_chain()
    r_ala = top.add_residue("ALA", ch_p)
    top.add_atom("CA", md.element.carbon, r_ala)
    r_xtal_hoh = top.add_residue("HOH", ch_p)
    top.add_atom("O", md.element.oxygen, r_xtal_hoh)
    top.add_atom("H1", md.element.hydrogen, r_xtal_hoh)
    top.add_atom("H2", md.element.hydrogen, r_xtal_hoh)

    ch_s = top.add_chain()
    r_bulk = top.add_residue("HOH", ch_s)
    top.add_atom("O", md.element.oxygen, r_bulk)
    top.add_atom("H1", md.element.hydrogen, r_bulk)
    top.add_atom("H2", md.element.hydrogen, r_bulk)

    with pytest.warns(UserWarning, match="ProteinComponent"):
        rep = check_protein_component_water_stripping(top, protein_atom_indices={0, 1, 2, 3}, output_selection="not water")
    assert rep["n_stripped_protein_water_atoms"] == 3
