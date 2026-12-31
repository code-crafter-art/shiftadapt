"""ShiftAdapt: Lightweight test-time dynamics & calibration adapter for frozen robot models."""

from .adapter import GPDualMAP, LinearKinematics, ShiftAdapter, simnorm_proj

__all__ = ["ShiftAdapter", "GPDualMAP", "LinearKinematics", "simnorm_proj"]
__version__ = "1.0.0"
