"""
mass_function/sheth_tormen.py
------------------------------
Sheth-Tormen mass function. Same interface as PressSchechter.

    f_ST(nu) = A sqrt(2a/pi) [1 + (a nu^2)^(-p)] nu exp(-a nu^2/2)
    a = 0.707, p = 0.3, A = 0.3222   (Sheth & Tormen 1999)
"""
import numpy as np
from sphalde.mass_function.press_schechter import (
    PressSchechter, SigmaFit, dndM_generic, SIGMA8_DEF,
)

A_ST    = 0.3222
A_PARAM = 0.707
P_ST    = 0.300


def f_ST(nu):
    """Sheth-Tormen multiplicity function."""
    nu = np.asarray(nu, dtype=float)
    a = A_PARAM
    return (A_ST * np.sqrt(2.0 * a / np.pi)
            * (1.0 + (a * nu**2)**(-P_ST))
            * nu * np.exp(-0.5 * a * nu**2))


def dndM_ST(M, dc, D, Om_m, Om_b, h=0.6766, sigma8=SIGMA8_DEF, sigma=None):
    """Sheth-Tormen dn/dM. If `sigma` is not given, the Viana & Liddle fit is used."""
    if sigma is None:
        sigma = SigmaFit(Om_m, Om_b, h, sigma8)
    return dndM_generic(M, dc, D, sigma, f_ST, Om_m)


class ShethTormen(PressSchechter):
    """Sheth-Tormen: inherits all integrals from PressSchechter."""
    multiplicity = staticmethod(f_ST)
    name = "ST"
