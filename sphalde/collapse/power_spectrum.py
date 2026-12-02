"""
sphalde/collapse/power_spectrum.py
----------------------------------
Linear matter power spectrum of a model by rescaling an early-time
reference spectrum with the model's own growth history:

    P_L(k, z) = P_L^ini(k) [D(z) / D(z_ini)]^2,   P_L^ini = P_L^LCDM(k, z_ini)

All models share the same initial spectrum, so differences between them
come only from D(z). This is valid while dark energy is negligible at
z_ini (check Omega_DE(z_ini) << 1 for early-dark-energy-like models).

The reference spectrum P_L^LCDM(k, z_ini) is obtained either from CLASS
(class_pk.get_pk_lcdm; requires classy) or from the symbolic emulator of
Bartlett et al. (2023) at z = 0, carried back to z_ini with the LCDM
growth factor computed by the code itself.

Units: k in h/Mpc, P in (h^-1 Mpc)^3.
"""
import warnings
import numpy as np
from scipy.interpolate import CubicSpline


def growth_spline(bs_solver, z_max: float, n: int = 400):
    """
    D(z) of a model from BackscalingSolver (one linear integration with
    dense output), splined in z. The normalisation is irrelevant because
    only ratios D(z)/D(z_ini) are used.
    """
    z = np.linspace(0.0, z_max, n)
    D, _ = bs_solver.compute_growth_factor_and_rate(z)
    return CubicSpline(z, D)


class LinearPowerSpectrum:
    """
    P_L(k, z) = Pk_ini(k) [D(z)/D(z_ini)]^2.

    Parameters
    ----------
    k       : array [h/Mpc]
    Pk_ini  : array, reference spectrum at z_ini [(h^-1 Mpc)^3]
    z_ini   : float
    D_of_z  : callable D(z) of the model (any normalisation)
    """

    def __init__(self, k, Pk_ini, z_ini, D_of_z):
        self.k      = np.asarray(k, dtype=float)
        self.Pk_ini = np.asarray(Pk_ini, dtype=float)
        self.z_ini  = float(z_ini)
        self._D     = D_of_z
        self._D_ini = float(D_of_z(z_ini))

    def __call__(self, z):
        return self.Pk_ini * (float(self._D(z)) / self._D_ini)**2

    # ---------------------------------------------------------------- #
    @classmethod
    def from_symbolic(cls, bs_model, bs_lcdm, z_ini=19.0, k=None,
                      sigma8=0.8083, Om_m=0.3103, Om_b=None, h=0.6766,
                      n_s=0.9665):
        """
        Reference spectrum from the symbolic emulator (LCDM, z=0), carried
        back to z_ini with D_LCDM computed by bs_lcdm, then rescaled with
        the model's growth from bs_model.
        """
        from sphalde.collapse.symbolic_pklin import plin_emulated
        if Om_b is None:
            Om_b = (0.02234 / 0.14205) * Om_m
        if k is None:
            k = np.logspace(-3, 1, 500)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Pk0 = plin_emulated(k, sigma8=sigma8, Om=Om_m, Ob=Om_b, h=h, ns=n_s)
        D_l = growth_spline(bs_lcdm, z_ini)
        Pk_ini = Pk0 * (float(D_l(z_ini)) / float(D_l(0.0)))**2
        return cls(k, Pk_ini, z_ini, growth_spline(bs_model, z_ini))

    @classmethod
    def from_class(cls, class_cosmo, bs_model, z_ini=19.0, k=None):
        """Reference spectrum P_LCDM(k, z_ini) directly from CLASS."""
        from sphalde.collapse.class_pk import get_pk_lcdm
        if k is None:
            k = np.logspace(-3, 1, 500)
        Pk_ini = get_pk_lcdm(class_cosmo, k, z_ini, class_cosmo.h())
        return cls(k, Pk_ini, z_ini, growth_spline(bs_model, z_ini))


__all__ = ["LinearPowerSpectrum", "growth_spline"]
