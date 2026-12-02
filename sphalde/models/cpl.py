"""
sphalde/models/cpl.py
---------------------
Chevallier-Polarski-Linder parametrization:
    w(a) = w0 + wa (1 - a)
    g(a) = a^{-3(1+w0+wa)} exp[-3 wa (1 - a)]

References: Chevallier & Polarski (2001); Linder (2003).

Default parameters: the best fit of DESI DR2 BAO + CMB + DES-Y5 supernovae,
w0 = -0.752, wa = -0.86 (DESI Collaboration 2025, arXiv:2503.14738, Eq. 28).
"""
import numpy as np
from sphalde.models.base_model import DarkEnergyModel, _OM_M, _OM_R


class CPL(DarkEnergyModel):
    """CPL dark energy, w(a) = w0 + wa (1 - a)."""

    def __init__(self, w0: float = -0.752, wa: float = -0.86,
                 Om_m: float = _OM_M, Om_de: float = None,
                 Om_r: float = _OM_R):
        super().__init__(name="CPL", Om_m=Om_m, Om_de=Om_de, Om_r=Om_r)
        self.w0 = w0
        self.wa = wa

    def w(self, x: float) -> float:
        a = np.exp(x)
        return self.w0 + self.wa * (1.0 - a)

    def f_de(self, x: float) -> float:
        """Closed-form g(a) for CPL."""
        a = np.exp(x)
        return (a ** (-3.0 * (1.0 + self.w0 + self.wa)) *
                np.exp(-3.0 * self.wa * (1.0 - a)))

    def __repr__(self):
        return f"CPL(w0={self.w0}, wa={self.wa})"
