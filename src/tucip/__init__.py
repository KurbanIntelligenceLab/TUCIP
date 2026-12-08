"""
TUCIP: Tunable Unbound Clouds for Interatomic Potentials.
"""

from .data.qm7x import ASGFQM7XV10, TUCIPQM7X
from .data.spice import ASGFMultiMolV10, TUCIPMultiMol
from .model import (
    TUCIP,
    ASGFForRMD17V10,
    ASGFv10,
    EquivariantDirectForceHead,
    EquivariantSplatCloudInit,
    SparseGraphonHTRBlock,
    verify_nonzero_gradients,
    verify_o3_equivariance,
    verify_o3_equivariance_v10,
)

__version__ = "0.1.0"

__all__ = [
    "ASGFForRMD17V10",
    "ASGFMultiMolV10",
    "ASGFQM7XV10",
    "ASGFv10",
    "EquivariantDirectForceHead",
    "EquivariantSplatCloudInit",
    "SparseGraphonHTRBlock",
    "TUCIP",
    "TUCIPMultiMol",
    "TUCIPQM7X",
    "__version__",
    "verify_nonzero_gradients",
    "verify_o3_equivariance",
    "verify_o3_equivariance_v10",
]
