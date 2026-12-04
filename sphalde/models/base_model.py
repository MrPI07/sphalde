"""
sphalde/models/base_model.py
----------------------------
Abstract base class for all dark energy models.

The independent variable is always x = ln a.
"""

from abc import ABC, abstractmethod
import numpy as np

# Radiation (photons + 3.046 massless neutrino species), T_CMB = 2.7255 K:
#   Omega_r0 h^2 = 2.4728e-5 * (1 + 0.2271*N_eff) = 4.1832e-5
OMEGA_R_H2 = 4.18343e-5
_H_DEF     = 0.6766


def omega_r_from_h(h: float, N_eff: float = 3.046) -> float:
    """Omega_r0 for T_CMB = 2.7255 K and N_eff relativistic species."""
    return 2.47282e-5 * (1.0 + 0.2271 * N_eff) / h**2


# Planck 2018 base parameters. Every model carries radiation by default and
# Omega_DE0 is fixed by flatness. Each solver then sets the radiation it needs:
# SphericalCollapseSolver removes it (the convention for delta_c and halos)
# and BackscalingSolver keeps it (it dominates at a_ini = 1e-4).
_OM_M  = 0.3103
_OM_R  = omega_r_from_h(_H_DEF)            # 9.138e-5
_OM_DE = 1.0 - _OM_M - _OM_R               # 0.68961
_OM_B  = (0.02234 / 0.14205) * _OM_M


class DarkEnergyModel(ABC):
    """
    Base class for dark energy models. Independent variable: x = ln a.

    A subclass implements w(x) and f_de(x) = g(a); the base class builds
    E(a) and the density parameters from them.
    """

    def __init__(self, name: str,
                 Om_m: float  = _OM_M,
                 Om_de: float = None,
                 Om_r: float  = None):
        """
        Om_de=None sets Om_de = 1 - Om_m - Om_r (flat universe).

        Om_r=None gives the default Omega_r0 for h = 0.6766 and N_eff = 3.046,
        which the solvers and the pipeline replace by the value for the actual
        H0 and N_eff. An explicit Om_r > 0 is the model's own radiation and is
        kept by set_radiation(True).
        """
        self._owns_radiation = Om_r is not None and Om_r > 0.0
        Om_r = _OM_R if Om_r is None else float(Om_r)
        self.name  = name
        self.Om_m  = Om_m
        self.Om_de = (1.0 - Om_m - Om_r) if Om_de is None else Om_de
        self.Om_r  = Om_r
        self.Om_b  = (0.02234 / 0.14205) * Om_m

    @property
    def owns_radiation(self) -> bool:
        """
        True if Omega_r0 belongs to the model: passed explicitly to the
        constructor, or evolved by a dynamical model (e.g. NonAbelian). Then
        set_radiation(True) keeps it instead of the value for H0 and N_eff.
        """
        return getattr(self, "_owns_radiation", False)

    @abstractmethod
    def w(self, x: float) -> float:
        """Dark energy equation of state w at x = ln a."""
        pass

    @abstractmethod
    def f_de(self, x: float) -> float:
        """Evolution of the dark energy density, g(a) = rho_DE(a)/rho_DE0, with g(1) = 1."""
        pass

    def cosmologic_quantities(self, x: float):
        """
        Background quantities at x = ln a.
        Returns: E(a), w(a), Omega_m(a), Omega_r(a), Omega_DE(a), g(a).
        """
        a   = np.exp(x)
        ga  = self.f_de(x)
        eos = self.w(x)
        E2  = self.Om_r / a**4 + self.Om_m / a**3 + self.Om_de * ga
        E_a = np.sqrt(max(E2, 1e-30))
        OmegaM  = self.Om_m  / (a**3 * E2)
        OmegaR  = self.Om_r  / (a**4 * E2)
        OmegaDE = self.Om_de * ga / E2
        return E_a, eos, OmegaM, OmegaR, OmegaDE, ga

    def set_radiation(self, include: bool, Om_r: float = None):
        """
        Add or remove radiation in the background of this model, for any model
        (semi-analytic or dynamical), without changing w(a) or g(a): E(a) and
        the Omega_i(a) are always built from self.Om_r, self.Om_m, self.Om_de.

        include=False -> Omega_r0 = 0
        include=True  -> Omega_r0 of the model itself if it owns one (see
                         owns_radiation: an explicit Om_r > 0 in the
                         constructor, or a dynamical model that evolves
                         radiation, such as NonAbelian); otherwise the given
                         Om_r, or, if None, the last Om_r given to this
                         method, or else the constructor value.

        A given Om_r is remembered even with include=False, so that a later
        set_radiation(True) (e.g. in BackscalingSolver) restores the value for
        the H0 and N_eff of the configuration.

        Flatness is kept with Omega_m0 fixed: the change in Omega_r0 goes into
        Omega_DE0, or into Omega_m0 for a model without dark energy (EdS).

        For a dynamical model the autonomous system is not re-solved; only the
        background seen by the collapse, halo or backscaling calculation changes.

        Returns self.
        """
        if not hasattr(self, "_Om_r_orig"):
            self._Om_r_orig  = self.Om_r
            self._Om_m_orig  = self.Om_m
            self._Om_de_orig = self.Om_de
        if Om_r is not None:
            self._Om_r_given = float(Om_r)
        if not include:
            target = 0.0
        elif self.owns_radiation:
            target = self._Om_r_orig
        else:
            given = getattr(self, "_Om_r_given", None)
            target = self._Om_r_orig if given is None else given
        delta = self._Om_r_orig - target          # amount to redistribute
        self.Om_r = target
        if self._Om_de_orig > 0.0:
            self.Om_m, self.Om_de = self._Om_m_orig, self._Om_de_orig + delta
        else:
            self.Om_m, self.Om_de = self._Om_m_orig + delta, self._Om_de_orig
        self.radiation = self.Om_r > 0.0
        return self

    def present_data(self) -> dict:
        """Present-day parameters of the model."""
        return {"Om_m": self.Om_m, "Om_de": self.Om_de,
                "Om_r": self.Om_r, "Om_b": self.Om_b, "w0": self.w(0.0)}

    def __repr__(self):
        return f"{self.__class__.__name__}('{self.name}')"
