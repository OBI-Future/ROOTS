"""Public ROOTS interfaces.

The end-to-end pipeline is imported lazily so lightweight utilities such as
superclass generation do not initialize the full vision-language dependency
stack merely because :mod:`roots` was imported.
"""

from __future__ import annotations

from typing import Any

from .config import ROOTSConfig, default_config_path, load_config
from .schemas import ROOTSPrediction

__all__ = [
    "ROOTSConfig",
    "ROOTSPipeline",
    "ROOTSPrediction",
    "default_config_path",
    "load_config",
]


def __getattr__(name: str) -> Any:
    if name == "ROOTSPipeline":
        from .pipeline import ROOTSPipeline

        return ROOTSPipeline
    raise AttributeError(name)
