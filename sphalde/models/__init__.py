"""Dark energy models. Each model is a class that supplies the background."""
from sphalde.models.base_model import DarkEnergyModel, omega_r_from_h
from sphalde.models.dynamic_base import DynamicDEModel
from sphalde.models.eds import EdS
from sphalde.models.lcdm import LCDM
from sphalde.models.wcdm import WCDM
from sphalde.models.cpl import CPL
from sphalde.models.nonabelian import NonAbelian

ALL_MODELS = {
    "EdS":        EdS,
    "LCDM":       LCDM,
    "wCDM":       WCDM,
    "CPL":        CPL,
    "NonAbelian": NonAbelian,
}


def get_model(name: str, **kwargs) -> DarkEnergyModel:
    """Instantiate a registered model by name, e.g. get_model("CPL", w0=-0.752, wa=-0.86)."""
    if name not in ALL_MODELS:
        raise ValueError(f"Model '{name}' not found. Available: {list(ALL_MODELS)}")
    return ALL_MODELS[name](**kwargs)


__all__ = ["DarkEnergyModel", "DynamicDEModel", "omega_r_from_h",
           "EdS", "LCDM", "WCDM", "CPL", "NonAbelian",
           "get_model", "ALL_MODELS"]
