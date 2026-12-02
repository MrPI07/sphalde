"""
sphalde/cosmology/background.py
-------------------------------
Flat FLRW background. All dark energy physics is delegated to the
DarkEnergyModel instance.
"""

import numpy as np
from scipy.integrate import quad
from sphalde.models.base_model import DarkEnergyModel


class FlatFLRW:
    """Flat background: H(z), distances and density parameters as functions of redshift."""

    c_kms = 2.998e5   # km/s

    def __init__(self, H0: float, de_model: DarkEnergyModel):
        self.H0       = H0
        self.de_model = de_model
        self.Om_m     = de_model.Om_m
        self.Om_de    = de_model.Om_de
        self.Om_r     = getattr(de_model, "Om_r", 0.0)

    # ------------------------------------------------------------------ #
    #  Interface to the dark energy model                                 #
    # ------------------------------------------------------------------ #

    def cosmologic_quantities(self, x: float):
        """
        Background quantities of the model at x = ln a.
        Returns: E(a), w(a), Omega_m(a), Omega_r(a), Omega_DE(a), g(a).
        """
        return self.de_model.cosmologic_quantities(x)

    def E(self, z: float) -> float:
        x = -np.log(1.0 + z)
        E_a, *_ = self.cosmologic_quantities(x)
        return E_a

    def H(self, z: float) -> float:
        return self.H0 * self.E(z)

    def Omega_m_z(self, z: float) -> float:
        x = -np.log(1.0 + z)
        _, _, OmegaM, _, _, _ = self.cosmologic_quantities(x)
        return OmegaM

    def Omega_r_z(self, z: float) -> float:
        x = -np.log(1.0 + z)
        _, _, _, OmegaR, _, _ = self.cosmologic_quantities(x)
        return OmegaR

    def Omega_de_z(self, z: float) -> float:
        x = -np.log(1.0 + z)
        _, _, _, _, OmegaDE, _ = self.cosmologic_quantities(x)
        return OmegaDE

    @property
    def h(self) -> float:
        """h = H0 / (100 km/s/Mpc)."""
        return self.H0 / 100.0

    def comoving_distance(self, z: float) -> float:
        """Comoving distance in Mpc (multiply by h for Mpc/h)."""
        val, _ = quad(lambda zp: 1.0/self.E(zp), 0.0, z, limit=200)
        return (self.c_kms / self.H0) * val

    def angular_diameter_distance(self, z: float) -> float:
        return self.comoving_distance(z) / (1.0 + z)

    def luminosity_distance(self, z: float) -> float:
        return self.comoving_distance(z) * (1.0 + z)

    def E_inv_a(self, x: float) -> float:
        """1/(a E(a)) at x = ln a."""
        a   = np.exp(x)
        E_a, *_ = self.cosmologic_quantities(x)
        return 1.0 / (a * E_a)

    def __repr__(self):
        return (f"FlatFLRW(H0={self.H0}, "
                f"Om_m={self.Om_m:.4f}, Om_r={self.Om_r:.4f}, Om_de={self.Om_de:.4f}, "
                f"model={self.de_model.name})")
