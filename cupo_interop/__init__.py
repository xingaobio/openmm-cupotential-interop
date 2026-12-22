"""Interoperability utilities and forensic guardrails for OpenMM, cuPotential, ParmEd, and OpenFE."""

from .alchemical_qc import (
    check_hybrid_junction_bond_distortion,
    check_protein_component_water_stripping,
    embed_congeneric_preserving_mapped_coords,
    mask_multistate_unwritten_frames,
    triclinic_mic_contacts,
)
from .cupotential import (
    CupotentialValidationError,
    preflight_validate_cupotential_system,
    swap_to_cupotential,
    verify_singlepoint_parity,
)
from .hmr import (
    WaterHMRLeakError,
    assert_solute_only_hmr,
    repartition_solute_hydrogens_only,
)

__version__ = "0.1.0"

__all__ = [
    "CupotentialValidationError",
    "WaterHMRLeakError",
    "assert_solute_only_hmr",
    "check_hybrid_junction_bond_distortion",
    "check_protein_component_water_stripping",
    "embed_congeneric_preserving_mapped_coords",
    "mask_multistate_unwritten_frames",
    "preflight_validate_cupotential_system",
    "repartition_solute_hydrogens_only",
    "swap_to_cupotential",
    "triclinic_mic_contacts",
    "verify_singlepoint_parity",
]
