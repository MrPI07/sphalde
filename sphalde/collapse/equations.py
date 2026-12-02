"""
sphalde/collapse/equations.py
-----------------------------
Spherical-collapse equations in x = ln a (the number of e-folds N in the paper).

Nonlinear equation:
    delta'' = -(1/2)[1 - Om_r - 3 w Om_DE] delta' + (4/3) delta'^2/(1+delta)
              + (3/2) Om_m (1+delta) delta

Linear equation:
    delta'' = -(1/2)[1 - Om_r - 3 w Om_DE] delta' + (3/2) Om_m delta

The friction term uses 2 + E'/E = (1/2)[1 - Om_r - 3 w Om_DE], so no
derivative of E(a) is taken numerically.
"""
from sphalde.cosmology.background import FlatFLRW


def odes_nonlinear(x: float, y: list, cosmo: FlatFLRW) -> list:
    """Right-hand side of the nonlinear equation. State: y = [delta_NL, delta_NL']."""
    delta, dp = y
    _, eos, OmegaM, OmegaR, OmegaDE, _ = cosmo.cosmologic_quantities(x)
    dpp = (-0.5*(1.0 - OmegaR - 3.0*eos*OmegaDE)*dp
           + (4.0/3.0)*dp**2/(1.0 + delta)
           + 1.5*OmegaM*(1.0 + delta)*delta)
    return [dp, dpp]


def odes_linear(x: float, y: list, cosmo: FlatFLRW) -> list:
    """Right-hand side of the linear equation. State: y = [delta_L, delta_L']."""
    delta, dp = y
    _, eos, OmegaM, OmegaR, OmegaDE, _ = cosmo.cosmologic_quantities(x)
    dpp = (-0.5*(1.0 - OmegaR - 3.0*eos*OmegaDE)*dp
           + 1.5*OmegaM*delta)
    return [dp, dpp]
