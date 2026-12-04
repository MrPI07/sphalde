"""
sphalde/models/eds.py
---------------------
Einstein-de Sitter: Om_m = 1, no dark energy.
"""
import numpy as np
from sphalde.models.base_model import DarkEnergyModel, _OM_R


class EdS(DarkEnergyModel):
    """Einstein-de Sitter universe (matter only)."""

    def __init__(self):
        # Like every model, EdS carries radiation by default: Om_m = 1 - Om_r.
        # SphericalCollapseSolver removes it (Om_m = 1, pure EdS). Om_r is the
        # default value (not the model's own), so the solvers and the pipeline
        # replace it by the value for the actual H0 and N_eff.
        super().__init__(name="EdS", Om_m=1.0 - _OM_R, Om_de=0.0)

    def w(self, x: float) -> float:
        return -1.0

    def f_de(self, x: float) -> float:
        return np.exp(-3.0 * x)    # irrelevant, since Om_de = 0

    # cosmologic_quantities is inherited from DarkEnergyModel: with Om_de = 0
    # it gives E^2 = Om_r a^-4 + Om_m a^-3, so EdS also follows set_radiation().
