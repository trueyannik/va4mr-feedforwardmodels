"""Model adapters. Real models (VGGT, π³) need the ``[model]`` extra and are imported lazily."""

from .base import GeometryModel, OracleModel, OracleNoise, Prediction

__all__ = ["GeometryModel", "OracleModel", "OracleNoise", "Prediction", "build_model"]


def build_model(name: str, **kwargs) -> GeometryModel:
    """Create a model by name: ``oracle`` or ``vggt``."""
    if name == "oracle":
        return OracleModel(**kwargs)
    if name == "vggt":
        from .vggt_model import VGGTModel

        return VGGTModel(**kwargs)
    raise ValueError(f"unknown model {name!r}")
