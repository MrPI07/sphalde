"""
sphalde/models/lcdm.py
----------------------
LambdaCDM: cosmological constant, w = -1, g(a) = 1.
"""
from sphalde.models.base_model import DarkEnergyModel, _OM_M, _OM_R


class LCDM(DarkEnergyModel):
    """Cosmological constant: w = -1 and constant dark energy density."""

    def __init__(self, Om_m: float = _OM_M, Om_de: float = None, Om_r: float = _OM_R):
        super().__init__(name="LCDM", Om_m=Om_m, Om_de=Om_de, Om_r=Om_r)

    def w(self, x: float) -> float:
        return -1.0

    def f_de(self, x: float) -> float:
        return 1.0
