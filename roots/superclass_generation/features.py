"""Class-centroid feature extraction for superclass generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors_file
from skimage.feature import hog
from torch import nn
from torchvision import transforms
from tqdm import tqdm

from .dataset import DatasetInventory


class FeatureExtractor(Protocol):
    """Interface for feature extractors that preserve input path order."""

    feature_dim: int | None

    def extract_paths(self, image_paths: tuple[Path, ...]) -> np.ndarray:
        """Return one feature row per image path, preserving input order."""

        ...


class HOGFeatureExtractor:
    """Extract fixed-size grayscale HOG vectors in input path order."""

    def __init__(self, image_size: int = 224) -> None:
        if image_size < 24:
            raise ValueError("HOG image size must be at least 24")
        self.image_size = image_size
        self.feature_dim: int | None = None

    def extract_paths(self, image_paths: tuple[Path, ...]) -> np.ndarray:
        """Return a float32 HOG matrix with one row per input path."""

        rows = []
        for path in image_paths:
            with Image.open(path) as source:
                image = source.convert("L").resize((self.image_size, self.image_size))
            row = hog(
                np.asarray(image),
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(3, 3),
                visualize=False,
                feature_vector=True,
            ).astype(np.float32, copy=False)
            rows.append(row)
        matrix = np.stack(rows)
        self.feature_dim = int(matrix.shape[1])
        return matrix


class DeepFeatureExtractor:
    """Offline ROOTS superclass feature extractor backed by a private weight file."""

    _ARCHITECTURE_ID = "vit_large_patch14_dinov2"

    def __init__(
        self,
        weights_path: str | Path,
        device: str,
        image_size: int = 518,
        batch_size: int = 8,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"ROOTS superclass feature weight not found: {self.weights_path}"
            )
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if image_size != 518:
            raise ValueError(
                "ROOTS superclass feature weight requires image_size=518"
            )
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.batch_size = batch_size
        self.feature_dim = 1024
        self.model = self._build_model(image_size)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def _build_model(self, image_size: int) -> nn.Module:
        model = timm.create_model(
            self._ARCHITECTURE_ID,
            pretrained=False,
            num_classes=0,
            img_size=image_size,
        )
        if self.weights_path.suffix.lower() == ".safetensors":
            payload = load_safetensors_file(
                str(self.weights_path),
                device="cpu",
            )
        else:
            # The public tool never falls back to pickle execution.  Legacy
            # private .pth assets are accepted only for a trusted one-time
            # conversion through PyTorch's weights-only loader.
            # 公开工具绝不回退执行 pickle；旧 .pth 仅限受信的一次性转换。
            payload = torch.load(
                self.weights_path,
                map_location="cpu",
                weights_only=True,
            )
        if isinstance(payload, dict):
            state = payload.get("model", payload.get("state_dict", payload))
        else:
            raise RuntimeError(
                "ROOTS superclass feature checkpoint must contain a state dictionary"
            )
        if not isinstance(state, dict):
            raise RuntimeError(
                "ROOTS superclass feature checkpoint has an invalid state dictionary"
            )
        state = {
            key[7:] if key.startswith("module.") else key: value
            for key, value in state.items()
        }
        missing, unexpected = model.load_state_dict(state, strict=False)
        unexpected = [key for key in unexpected if key != "mask_token"]
        if missing or unexpected:
            raise RuntimeError(
                "ROOTS superclass feature weight is incompatible: "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        return model.to(self.device).eval()

    @torch.inference_mode()
    def extract_paths(self, image_paths: tuple[Path, ...]) -> np.ndarray:
        """Return a float32 deep-feature matrix in input path order."""

        batches = []
        for start in range(0, len(image_paths), self.batch_size):
            paths = image_paths[start : start + self.batch_size]
            images = []
            for path in paths:
                with Image.open(path) as source:
                    images.append(self.transform(source.convert("RGB")))
            tensor = torch.stack(images).to(self.device)
            features = self.model(tensor)
            batches.append(features.float().cpu().numpy())
        return np.concatenate(batches, axis=0).astype(np.float32, copy=False)


def create_feature_extractor(
    method: str,
    image_size: int,
    batch_size: int,
    device: str,
    weights_path: str | Path | None,
) -> FeatureExtractor:
    """Create the requested HOG or local-weight deep feature extractor."""

    if method == "hog":
        return HOGFeatureExtractor(image_size=image_size)
    if method == "deep":
        if weights_path is None:
            raise ValueError("weights_path is required for deep features")
        return DeepFeatureExtractor(
            weights_path=weights_path,
            device=device,
            image_size=image_size,
            batch_size=batch_size,
        )
    raise ValueError(f"Unknown feature method: {method}")


def extract_class_features(
    inventory: DatasetInventory,
    output_archive: str | Path,
    metadata_path: str | Path,
    method: str = "deep",
    image_size: int = 518,
    batch_size: int = 8,
    device: str = "cuda:0",
    weights_path: str | Path | None = None,
) -> dict:
    """Extract class centroids and write an aligned NPZ archive and metadata.

    Inventory order is preserved across the archive's class_names, features,
    and sample_counts arrays. The returned dictionary is the metadata document
    written to metadata_path.
    """

    extractor = create_feature_extractor(
        method=method,
        image_size=image_size,
        batch_size=batch_size,
        device=device,
        weights_path=weights_path,
    )

    class_names = []
    sample_counts = []
    centroids = []
    for item in tqdm(inventory.classes, desc="Extracting class features"):
        rows = extractor.extract_paths(item.image_paths)
        if rows.ndim != 2 or rows.shape[0] != len(item.image_paths):
            raise RuntimeError(f"Invalid feature output for class {item.name!r}: {rows.shape}")
        class_names.append(item.name)
        sample_counts.append(len(item.image_paths))
        centroids.append(rows.mean(axis=0, dtype=np.float64).astype(np.float32))

    feature_matrix = np.stack(centroids)
    archive_path = Path(output_archive).expanduser().resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        archive_path,
        class_names=np.asarray(class_names),
        features=feature_matrix,
        sample_counts=np.asarray(sample_counts, dtype=np.int64),
    )

    metadata = {
        "schema_version": 1,
        "feature_method": method,
        "feature_dim": int(feature_matrix.shape[1]),
        "class_count": len(class_names),
        "sample_count": int(sum(sample_counts)),
        "source_split": inventory.source_split.name,
        "image_size": image_size,
        "archive": archive_path.name,
    }
    metadata_output = Path(metadata_path).expanduser().resolve()
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def load_feature_archive(path: str | Path) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Load and validate row-aligned class names, centroids, and sample counts.

    Archive order is preserved because sorting any one array would break row
    alignment with the other two arrays.
    """

    archive_path = Path(path).expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Feature archive not found: {archive_path}")
    with np.load(archive_path, allow_pickle=False) as archive:
        class_names = tuple(str(item) for item in archive["class_names"].tolist())
        features = archive["features"].astype(np.float64)
        sample_counts = archive["sample_counts"].astype(np.int64)
    if features.ndim != 2 or features.shape[0] != len(class_names):
        raise ValueError("Feature archive has inconsistent shapes")
    if len(sample_counts) != len(class_names) or np.any(sample_counts <= 0):
        raise ValueError("Feature archive has invalid sample counts")
    return class_names, features, sample_counts
