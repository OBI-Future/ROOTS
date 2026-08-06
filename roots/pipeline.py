"""End-to-end ROOTS single-image inference pipeline."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image

from .config import ROOTSConfig, load_config
from .corpus_retriever import ROOTSCorpusRetriever
from .schemas import ROOTSPrediction, VisualCandidate
from .visual_classifier import ROOTSVisualCoarseClassifier
from .vl_classifier import ROOTSVLClassifier


class ROOTSPipeline:
    """Compose the visual classifier, versioned corpus, and optional VL model.

    All three runtime assets must come from the same release index.  In
    particular, the ordered labels loaded by :class:`ROOTSCorpusRetriever`
    define the semantic meaning of every visual output index.
    """

    def __init__(self, config: ROOTSConfig, load_vl: bool = True) -> None:
        self.config = config
        self.corpus = ROOTSCorpusRetriever(
            config.assets.corpus_dir,
            expected_classes=config.visual.num_classes,
            visual_checkpoint=config.assets.visual_checkpoint,
        )
        self.visual = ROOTSVisualCoarseClassifier(
            config.assets.visual_checkpoint,
            class_names=self.corpus.class_names,
            config=config.visual,
            device=config.device,
        )
        self.vl = (
            ROOTSVLClassifier(
                config.assets.vl_checkpoint,
                config=config.vl,
                device=config.device,
            )
            if load_vl
            else None
        )

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        device: str | None = None,
        load_vl: bool = True,
    ) -> ROOTSPipeline:
        """Build a pipeline from YAML, optionally overriding its configured device."""

        config = load_config(config_path)
        if device is not None:
            config = config.with_device(device)
        return cls(config, load_vl=load_vl)

    @staticmethod
    def _sync(device: str) -> None:
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(torch.device(device))

    def predict(self, image_path: str | Path) -> ROOTSPrediction:
        """Recognize one local image without serializing its absolute path."""

        path = Path(image_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Input image not found: {path}")
        with Image.open(path) as source:
            image = source.convert("RGB")
        return self.predict_image(image, image_reference=f"file://{path.name}")

    def predict_image(
        self,
        image: Image.Image,
        image_reference: str = "memory://image",
    ) -> ROOTSPrediction:
        """Run the complete pipeline on an in-memory image."""
        image = image.convert("RGB")

        self._sync(self.config.device)
        visual_started = time.perf_counter()
        visual_rows = self.visual.predict(image)
        self._sync(self.config.device)
        visual_seconds = time.perf_counter() - visual_started

        candidates = tuple(
            VisualCandidate(
                rank=rank,
                class_id=class_id,
                class_name=class_name,
                probability=probability,
                corpus=self.corpus.get(class_name),
            )
            for rank, (class_id, class_name, probability) in enumerate(
                visual_rows, start=1
            )
        )
        prompt = self.corpus.build_prompt(
            [candidate.class_name for candidate in candidates]
        )

        if self.vl is None:
            return ROOTSPrediction(
                image=image_reference,
                prediction=None,
                raw_response="",
                visual_top5=candidates,
                prompt=prompt,
                timings_seconds={"visual": visual_seconds, "vl": 0.0, "total": visual_seconds},
            )

        self._sync(self.config.device)
        vl_started = time.perf_counter()
        response = self.vl.predict(image, prompt)
        self._sync(self.config.device)
        vl_seconds = time.perf_counter() - vl_started
        prediction = self.vl.parse_class_name(response, self.corpus.class_names)
        return ROOTSPrediction(
            image=image_reference,
            prediction=prediction,
            raw_response=response,
            visual_top5=candidates,
            prompt=prompt,
            timings_seconds={
                "visual": visual_seconds,
                "vl": vl_seconds,
                "total": visual_seconds + vl_seconds,
            },
        )
