"""
sphalde/models/nonabelian.py
----------------------------
Massive non-Abelian SU(2) gauge field (Guarnizo et al. 2020, arXiv:2007.12964),
which drives both inflation and the late-time acceleration.

Autonomous system of five equations in x = ln a (SPHALDE paper, Appendix A):
    state z = [x, y, w, zeta, Omega_r]
with w the normalized mass term, m phi / (sqrt(2) m_P a H), and zeta the
normalized amplitude called z in both papers. The mass term is set by the
parameter of Guarnizo et al. (Eq. 22),
    omega = m^2 / H^2 = w^2 / zeta^2,
so its initial value omega_i fixes w_i = zeta_i sqrt(omega_i). Guarnizo et al.
use omega_i = 5e-29; Omega_m > 0 initially requires omega_i < 1.57e-15 for the
default initial conditions, and values above about 1e-26 do not give a viable
expansion history (the integration then stops with an error).

The initial conditions are set at redshift z_ini and can be changed through
the constructor, e.g.

    NonAbelian()                     # default: omega_i = 0 (no mass term)
    NonAbelian(omega_i=5e-29)        # value of Guarnizo et al., Eq. (74)

Reproducing Fig. 12 of Guarnizo et al. The Mathematica notebook used for that
figure omits the force of the mass term, +w^2/zeta, in the equation for x'
(present in their Eqs. 12, 16 and 56), and starts each curve at a different
e-fold N_ini (-18.55, -19, -19.15 and -19.2 for omega_i = 5e-26, 3e-27, 6e-28
and 0) instead of the common z_ini of their Eq. (73). Both choices are
available for comparison only:

    NonAbelian(omega_i=3e-27, mass_force=False, N_ini=-19.0)

The default (mass_force=True) solves the published equations.

from Python, or from the command line and the configuration file:

    python run.py --models NonAbelian --param NonAbelian.omega_i=5e-29
    python run.py --models NonAbelian --omega-i 5e-29
"""
import numpy as np
from sphalde.models.dynamic_base import DynamicDEModel


class NonAbelian(DynamicDEModel):
    """
    Non-Abelian dark energy. w(x) and g(x) are splined after solving the system once.

    Parameters (initial conditions at z_ini and the coupling alpha)
    ----------
    omega_i  : initial value of omega = m^2/H^2 (Guarnizo et al., Eq. 22); the
               normalized mass term starts at w_i = zeta_i sqrt(omega_i).
               Default 0: the mass term never contributes.
    x_i, y_i : initial values of x and y
    zeta_i   : initial value of zeta (z in the paper)
    Omega_ri : initial radiation density parameter
    alpha    : coupling of the quartic term
    z_ini    : redshift at which the initial conditions are set
    N_ini    : alternatively, the e-fold N = ln a = -ln(1 + z_ini) of the initial
               conditions (overrides z_ini)
    mass_force : include the force of the mass term, +w^2/zeta, in x' (default
               True, as in the published equations). False reproduces the
               Mathematica notebook behind Fig. 12 of Guarnizo et al.;
               comparison only.
    a_max    : end of the integration (default 10, i.e. 1 + z = 0.1), so that
               w_DE can be evaluated in the future with w_z(z), z >= z_min
    """

    def __init__(self, omega_i: float = 0.0, x_i: float = 3.0e-30, y_i: float = 1.0e-3,
                 zeta_i: float = 1.1e5, Omega_ri: float = 0.99998,
                 alpha: float = 1.0e9, z_ini: float = 2.18e8, a_max: float = None,
                 N_ini: float = None, mass_force: bool = True):
        if omega_i < 0:
            raise ValueError("omega_i = m^2/H^2 must be non-negative")
        self._omega_i  = float(omega_i)
        self._xi       = float(x_i)
        self._yi       = float(y_i)
        self._zi       = float(zeta_i)
        self._omega_ri = float(Omega_ri)
        self._alpha    = float(alpha)
        self._z0       = float(np.expm1(-N_ini)) if N_ini is not None else float(z_ini)
        self._mass_force = bool(mass_force)
        # Om_m and Om_de are placeholders: the base class reads the present-day
        # values from the solution of the system.
        super().__init__(name="NonAbelian", Om_m=0.3103, Om_de=0.6897, a_max=a_max)

    def _initial_conditions(self) -> dict:
        x0 = np.log(1.0 / (1.0 + self._z0))
        w_i = self._zi * np.sqrt(self._omega_i)        # normalized mass term
        y0 = np.array([self._xi, self._yi, w_i,
                       self._zi, self._omega_ri])
        return {"x0": x0, "y0": y0}

    def _dynamic_eq(self, x: float, z: np.ndarray) -> np.ndarray:
        """Eqs. (A13)-(A17) of the paper; z = [x, y, w, zeta, Omega_r]."""
        alpha = self._alpha

        q = 0.5 * (1.0 + z[0]**2 * (1.0 - 12.0*alpha*z[3]**4)
                   + z[1]**2 - z[2]**2 + z[4])

        denom = 1.0 + 4.0*alpha*z[3]**4
        dz0 = (z[0]*q
               - (2.0*(z[1]**2/z[3]) + 8.0*alpha*z[0]**2*z[3]**3
                  + z[0]*(1.0 - 12.0*alpha*z[3]**4)
                  + (z[2]**2/z[3] if self._mass_force else 0.0)) / denom)
        dz1 = z[1] * (2.0*(z[0]/z[3]) + q - 1.0)
        dz2 = z[2] * (z[0]/z[3] + q)
        dz3 = z[0] - z[3]
        dz4 = 2.0*z[4]*(q - 1.0)

        return np.array([dz0, dz1, dz2, dz3, dz4])

    def _extract_w(self, z: np.ndarray) -> float:
        alpha = self._alpha
        num = z[0]**2*(1.0 - 12.0*alpha*z[3]**4) + z[1]**2 - z[2]**2
        den = z[0]**2*(1.0 + 4.0*alpha*z[3]**4) + z[1]**2 + z[2]**2
        if abs(den) < 1e-30:
            return -1.0
        return (1.0/3.0) * num / den

    def _extract_Om_m(self, z: np.ndarray) -> float:
        alpha = self._alpha
        return 1.0 - z[0]**2*(1.0+4.0*alpha*z[3]**4) - z[1]**2 - z[2]**2 - z[4]

    def _extract_Om_de(self, z: np.ndarray) -> float:
        alpha = self._alpha
        return z[0]**2*(1.0+4.0*alpha*z[3]**4) + z[1]**2 + z[2]**2

    def _extract_Om_r(self, z: np.ndarray) -> float:
        """Omega_r is part of the autonomous system (z[4])."""
        return z[4]

    def __repr__(self):
        extra = "" if self._mass_force else ", mass_force=False"
        return f"NonAbelian(omega_i={self._omega_i:g}{extra})"
