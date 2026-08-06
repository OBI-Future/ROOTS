"""Configuration loading and validation for ROOTS inference."""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AssetConfig:
    """Paths to the visual, vision-language, and corpus runtime assets."""

    visual_checkpoint: Path
    vl_checkpoint: Path
    corpus_dir: Path


@dataclass(frozen=True)
class VisualConfig:
    """Hyperparameters for visual preprocessing and Top-K classification."""

    num_classes: int
    top_k: int
    image_size: int
    dropout: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


@dataclass(frozen=True)
class VLConfig:
    """Generation settings for the vision-language classifier."""

    max_new_tokens: int
    num_beams: int


@dataclass(frozen=True)
class ROOTSConfig:
    """Resolved runtime configuration for one local ROOTS run."""

    project_root: Path
    device: str
    assets: AssetConfig
    visual: VisualConfig
    vl: VLConfig

    def with_device(self, device: str) -> ROOTSConfig:
        """Return a copy of this configuration using the requested device."""

        return ROOTSConfig(
            project_root=self.project_root,
            device=device,
            assets=self.assets,
            visual=self.visual,
            vl=self.vl,
        )


def default_config_path() -> Path:
    """Return the configured YAML path or the read-only packaged default.

    `ROOTS_CONFIG` selects an external configuration.  Otherwise the installed
    package resource is used, which keeps console entry points functional after
    a wheel installation.  Relative asset paths are resolved from `ROOTS_HOME`
    (when set) or from the source checkout containing an external config.
    """

    configured = os.getenv("ROOTS_CONFIG", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    resource = resources.files("roots").joinpath("resources", "inference.yaml")
    return Path(str(resource)).resolve()


def _require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing configuration key: {section}.{key}")
    return mapping[key]


def _resolve(project_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _triplet(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three values")
    return tuple(float(item) for item in value)


def load_config(path: str | Path) -> ROOTSConfig:
    """Load, validate, and resolve a ROOTS YAML configuration file."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML object: {config_path}")

    configured_home = os.getenv("ROOTS_HOME", "").strip()
    if configured_home:
        project_root = Path(configured_home).expanduser().resolve()
    elif config_path.parent.name == "resources" and config_path.parent.parent.name == "roots":
        # Installed defaults cannot know where the separately downloaded HF
        # assets live.  The caller's working directory is the least surprising
        # local default; installed CLI users should set ROOTS_HOME explicitly.
        project_root = Path.cwd().resolve()
    else:
        project_root = config_path.parent.parent
    if not project_root.is_dir():
        raise FileNotFoundError(f"ROOTS project home does not exist: {project_root}")
    runtime = _require(raw, "runtime", "root")
    assets = _require(raw, "assets", "root")
    visual = _require(raw, "visual", "root")
    vl = _require(raw, "vl", "root")

    visual_config = VisualConfig(
        num_classes=int(_require(visual, "num_classes", "visual")),
        top_k=int(_require(visual, "top_k", "visual")),
        image_size=int(_require(visual, "image_size", "visual")),
        dropout=float(_require(visual, "dropout", "visual")),
        mean=_triplet(_require(visual, "mean", "visual"), "visual.mean"),
        std=_triplet(_require(visual, "std", "visual"), "visual.std"),
    )
    if visual_config.num_classes <= 0:
        raise ValueError("visual.num_classes must be positive")
    if not 1 <= visual_config.top_k <= visual_config.num_classes:
        raise ValueError("visual.top_k must be between 1 and visual.num_classes")
    if visual_config.image_size <= 0:
        raise ValueError("visual.image_size must be positive")

    vl_config = VLConfig(
        max_new_tokens=int(_require(vl, "max_new_tokens", "vl")),
        num_beams=int(_require(vl, "num_beams", "vl")),
    )
    if vl_config.max_new_tokens <= 0 or vl_config.num_beams <= 0:
        raise ValueError("VL generation values must be positive")

    return ROOTSConfig(
        project_root=project_root,
        device=str(_require(runtime, "device", "runtime")),
        assets=AssetConfig(
            visual_checkpoint=_resolve(
                project_root, _require(assets, "visual_checkpoint", "assets")
            ),
            vl_checkpoint=_resolve(
                project_root, _require(assets, "vl_checkpoint", "assets")
            ),
            corpus_dir=_resolve(project_root, _require(assets, "corpus_dir", "assets")),
        ),
        visual=visual_config,
        vl=vl_config,
    )
