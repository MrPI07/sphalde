"""
sphalde/models/wcdm.py
----------------------
wCDM: constant equation of state.
    w(a) = w0,    g(a) = a^{-3(1+w0)}
w0 = -1 recovers LambdaCDM; wCDM is CPL with wa = 0.
"""
import numpy as np
from sphalde.models.base_model import DarkEnergyModel, _OM_M, _OM_R


class WCDM(DarkEnergyModel):
    """Dark energy with constant w."""

    def __init__(self, w0: float = -0.9, Om_m: float = _OM_M,
                 Om_de: float = None, Om_r: float = _OM_R):
        super().__init__(name="wCDM", Om_m=Om_m, Om_de=Om_de, Om_r=Om_r)
        self.w0 = w0

    def w(self, x: float) -> float:          # x = ln a
        return self.w0

    def f_de(self, x: float) -> float:       # g(a) = a^{-3(1+w0)}
        return np.exp(-3.0 * (1.0 + self.w0) * x)

    def __repr__(self):
        return f"WCDM(w0={self.w0})"
