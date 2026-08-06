"""Inference wrapper for ROOTS-visual-粗分类器."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import timm
import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors_file
from torch import nn
from torchvision import transforms

from .config import VisualConfig


class _VisualCheckpointModel(nn.Module):
    """Architecture kept identical to the model stored in the checkpoint."""

    def __init__(self, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_base", pretrained=False, num_classes=0
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.backbone.num_features, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute classification logits for a batch of images."""

        return self.classifier(self.backbone(images))


class ROOTSVisualCoarseClassifier:
    """Return the 1771-class distribution and its highest-probability classes."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        class_names: Sequence[str],
        config: VisualConfig,
        device: str,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.class_names = tuple(class_names)
        self.config = config
        self.device = torch.device(device)
        self._validate_device()
        if len(self.class_names) != config.num_classes:
            raise ValueError(
                f"Class mapping has {len(self.class_names)} entries; "
                f"expected {config.num_classes}"
            )

        self.transform = transforms.Compose(
            [
                transforms.Resize((config.image_size, config.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.mean, std=config.std),
            ]
        )
        self.model = _VisualCheckpointModel(config.num_classes, config.dropout)
        self._load_checkpoint()
        self.model.to(self.device).eval()

    def _validate_device(self) -> None:
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if self.device.type == "cuda" and self.device.index is not None:
            if self.device.index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device does not exist: {self.device}")

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"ROOTS-visual-粗分类器 weight not found: {self.checkpoint_path}"
            )
        if self.checkpoint_path.suffix.lower() == ".safetensors":
            payload = load_safetensors_file(
                str(self.checkpoint_path),
                device="cpu",
            )
        else:
            # Never fall back to pickle-based torch.load.  `.pth` assets must
            # be trusted, checksum-verified state dictionaries loadable by the
            # restricted weights-only unpickler.
            # 绝不回退到 pickle 加载；.pth 必须经哈希校验并且仅包含权重。
            payload = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=True
            )
        if not isinstance(payload, dict):
            raise RuntimeError("ROOTS-visual checkpoint must contain a state dictionary")
        state = payload.get("model_state_dict", payload)
        if not isinstance(state, dict):
            raise RuntimeError("ROOTS-visual checkpoint has an invalid state dictionary")
        state = {
            key[7:] if key.startswith("module.") else key: value
            for key, value in state.items()
        }
        head = state.get("classifier.1.weight")
        if head is None or int(head.shape[0]) != self.config.num_classes:
            raise RuntimeError("ROOTS-visual-粗分类器 output dimension is incompatible")
        self.model.load_state_dict(state, strict=True)

    @torch.inference_mode()
    def predict_probabilities(self, image: Image.Image) -> torch.Tensor:
        """Return all 1771 class probabilities as a CPU tensor."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        return torch.softmax(self.model(tensor), dim=1)[0].cpu()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> list[tuple[int, str, float]]:
        """Return the configured Top-K classes and probabilities for one image."""

        probabilities = self.predict_probabilities(image)
        values, indices = torch.topk(probabilities, k=self.config.top_k)
        return [
            (int(index.item()), self.class_names[int(index.item())], float(value.item()))
            for value, index in zip(values, indices, strict=True)
        ]
